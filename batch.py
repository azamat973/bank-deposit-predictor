"""Batch input, validation, inference and export. Never cache uploaded records."""
import calendar
import csv
import io
import re
import zipfile

import pandas as pd
from openpyxl import load_workbook
from features import prepare_features

LIMIT = 500
MAX_BYTES = 2_000_000
COLS = "age job marital education default balance housing loan contact day month campaign pdays previous poutcome".split()
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
OPTIONS = {
    "job": "admin. blue-collar entrepreneur housemaid management retired self-employed services student technician unemployed".split(),
    "marital": ["married", "divorced", "single"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "contact": ["cellular", "telephone", "unknown"],
    "month": MONTHS,
    "poutcome": ["unknown", "failure", "other", "success"],
    **{key: ["yes", "no"] for key in ("default", "housing", "loan")},
}
RANGES = dict(age=(18,95), balance=(-8019,102127), day=(1,31), campaign=(1,63),
              pdays=(-1,871), previous=(0,275))


def excel(df):
    out = io.BytesIO()
    with pd.ExcelWriter(out,engine="openpyxl") as writer:
        df.to_excel(writer,index=False,sheet_name="Clients")
        sheet = writer.sheets["Clients"]
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width = min(65,max(13,max(len(str(c.value)) for c in column)+3))
    return out.getvalue()


def csv_bytes(df):
    # Keep phone strings literal when the CSV is opened with spreadsheet software.
    if "phone_number" in df:
        df=df.copy()
        df["phone_number"]=df.phone_number.map(lambda x: "'"+x if isinstance(x,str) and x.startswith("+") else x)
    return df.to_csv(index=False).encode("utf-8-sig")


def read_table(data, filename):
    if len(data)>MAX_BYTES:
        raise ValueError("Maximum file size is 2 MB.")
    if filename.lower().endswith(".xlsx"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if len(archive.filelist)>300 or sum(m.file_size for m in archive.filelist)>12_000_000:
                raise ValueError("Workbook too large. Export a smaller file as CSV.")
        book = load_workbook(io.BytesIO(data),read_only=True,data_only=False,keep_links=False)
        try:
            sheet = book.worksheets[0]
            if (sheet.max_column or 0)>32 or (sheet.max_row or 0)>LIMIT+1:
                raise ValueError("Use up to 500 records and 32 columns on the first sheet.")
            sheet.reset_dimensions()
            return collect(sheet.iter_rows(values_only=True))
        finally:
            book.close()
    if not filename.lower().endswith(".csv"):
        raise ValueError("Choose a CSV or XLSX file.")
    raw = data.decode("utf-8-sig")
    first = raw.split("\n",1)[0]
    sep = max([",",";","\t"],key=first.count)
    return collect(csv.reader(io.StringIO(raw),delimiter=sep,strict=True))


def collect(rows):
    header = [str(v or "").strip().lower() for v in next(rows,[])]
    if not header or len(header)>32 or "" in header or len(header)!=len(set(header)):
        raise ValueError("Use a single header row with unique, non-empty column names.")
    if "calls_made" in header and "campaign" in header:
        raise ValueError("Use either campaign or calls_made, not both.")
    required = set(COLS)
    if "calls_made" in header:
        required.remove("campaign")
    missing = sorted(required-set(header))
    if missing:
        raise ValueError("Missing columns: "+", ".join(missing))
    records = []
    for n,row in enumerate(rows,2):
        if n>LIMIT+1:
            raise ValueError("Maximum 500 rows. Split the file into smaller groups.")
        if not any(str(c).strip() for c in row if c is not None):
            continue
        item = {k: str(v).strip() if v is not None else "" for k,v in zip(header,row)}
        item["_row"] = n
        item["_width"] = len(row)>len(header)
        records.append(item)
    if not records:
        raise ValueError("Add at least one client below the header.")
    return records


def validate(records):
    clean, status = [], []
    for r in records:
        errors = ["Too many fields"] if r["_width"] else []
        cid = r.get("client_id","") or f"ROW-{r['_row']}"
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,39}",cid):
            cid = f"ROW-{r['_row']}"
            errors.append("Use a short anonymous client_id, e.g. C-01")
        x = {}
        for k,opts in OPTIONS.items():
            v = r.get(k,"").lower()
            if k=="job" and v=="admin":
                v="admin."
            if k=="month" and v in [calendar.month_name[i].lower() for i in range(1,13)]:
                v=v[:3]
            if v not in opts:
                errors.append(f"Check {k}")
            x[k]=v
        for k,(lo,hi) in RANGES.items():
            offset = int(k=="campaign" and "calls_made" in r)
            key = "calls_made" if offset else k
            v = r.get(key,"")
            if not re.fullmatch(r"-?\d{1,10}(?:\.0+)?",v) or not lo<=int(float(v))+offset<=hi:
                errors.append(f"{key} must be {lo-offset} to {hi-offset}")
            else:
                x[k]=int(float(v))+offset
        if not errors:
            if x["day"]>calendar.monthrange(2012,MONTHS.index(x["month"])+1)[1]:
                errors.append("Day does not exist in this month")
            if x["pdays"]==-1:
                if x["previous"]!=0 or x["poutcome"]!="unknown":
                    errors.append("No history requires previous=0 and poutcome=unknown")
            elif x["pdays"]==0 or x["previous"]<1:
                errors.append("Past contact requires pdays and previous of at least 1")
        if not errors:
            clean.append(x)
        status.append({"file_row":r["_row"],"client_id":cid,"prediction":"","probability_pct":None,
                       "status":" / ".join(errors) or "OK"})
    return pd.DataFrame(clean,columns=COLS),pd.DataFrame(status)


def score(model, valid, report, ranked=False):
    out=report.copy()
    ok=out.status.eq("OK")
    if len(valid):
        X=prepare_features(valid)
        out.loc[ok,"prediction"]=["Yes" if y==1 else "No" for y in model.predict(X)]
        out.loc[ok,"probability_pct"]=(100*model.predict_proba(X)[:,list(model.classes_).index(1)])
    out["probability_pct"]=pd.to_numeric(out["probability_pct"])
    if ranked:
        # Sort before rounding. Exact ties retain original file order.
        out = out.sort_values("probability_pct", ascending=False,
                              kind="stable", na_position="last").reset_index(drop=True)
        rank = pd.Series(range(1, len(valid)+1), dtype="Int64")
        out.insert(0, "rank", rank)
    out["probability_pct"] = out.probability_pct.round(2)
    return out


def clean_contact(row):
    name = " ".join(row.get("full_name","").split())
    if len(name)>90 or not all(ch.isalpha() or ch in " -'’." for ch in name) or not name[:1].isalpha():
        name = ""
    value = row.get("phone_number","").strip()
    if value.startswith("'+"):
        value=value[1:]
    if re.fullmatch(r"\+7 700 XXX XX [0-9]{2}", value):
        return name,value
    if not re.fullmatch(r"\+?[0-9 ()-]{7,28}",value):
        return name,""
    digits = re.sub("[^0-9]", "", value)
    if len(digits)==11 and digits.startswith("8") and not value.startswith("+"):
        digits = "7"+digits[1:]
    if not re.fullmatch("[1-9][0-9]{7,14}",digits):
        return name,""
    if not value.startswith("+") and not (len(digits)==11 and digits.startswith("7")):
        return name,""
    return name,"+"+digits


def attach_contacts(results, records):
    # Source rows are unique even when a client ID appears more than once.
    directory = {row["_row"]:clean_contact(row) for row in records}
    table=results.copy()
    table["full_name"]=[directory[n][0] for n in table.file_row]
    table["phone_number"]=[directory[n][1] for n in table.file_row]
    return table


def contact_panel(st, display, digest):
    show = st.toggle("Show phone numbers in table and downloads", value=False,key="reveal_"+digest)
    visible = display.copy()
    if not show:
        visible["phone_number"] = visible.phone_number.map(
            lambda x: "••• •• "+x[-2:] if x else "")
    st.caption("Search selects a contact. The full ranking stays below. Downloads follow the phone visibility setting.")
    options=display[display.status.eq("OK")].index.tolist()
    def label(i):
        item=display.loc[i]
        return f"#{item['rank']}   {item.full_name or item.client_id}  ·  {item.client_id}  ·  {item.probability_pct:.2f}%"
    chosen=st.selectbox("Find by name or ID",options,format_func=label,key="who_"+digest)
    contact=display.loc[chosen]
    number=contact.phone_number
    with st.container(border=True):
        st.text(f"{contact.full_name or contact.client_id}  ·  {contact.client_id}")
        if not number:
            st.info("Phone unavailable. Provide phone_number as text with a country code.")
        elif not show:
            st.text(visible.loc[chosen,"phone_number"])
            st.caption("Turn on Show phone numbers for contact details.")
        else:
            st.code(number,language=None)
            if re.fullmatch(r"\+[1-9][0-9]{7,14}",number):
                st.html(f'<a style="color:#08795b;font-weight:600" href="tel:{number}">Open dialer</a>')
                st.caption("Requires a phone app. Confirm the call on your device.")
            else:
                st.caption("Masked demo number. Calling is disabled.")
        log=st.session_state.setdefault("call_log_"+digest,{})
        choices=["Not called","No answer","Call back","Reached"]
        row=int(contact.file_row)
        log[row]=st.selectbox("Call status",choices,index=choices.index(log.get(row,choices[0])),
                              key=f"result_{digest}_{row}")
        st.caption("Status changes last for this session. Export the list before closing.")
    visible["call_status"]=[log.get(n,"Not called") if ok=="OK" else "" for n,ok in zip(display.file_row,display.status)]
    return visible


def render_batch(st, model):
    import hashlib
    st.subheader("Call priority")
    st.write("Upload one row per client. See every prediction, highest probability first. Use the client ID and source row to match your file.")
    st.warning("Public course demo. Use synthetic data only. Do not upload real bank records, names, phone numbers or account details.")
    with st.expander("File format and accepted values"):
        st.write("Use the first worksheet or a UTF-8 CSV with commas, semicolons or tabs. Keep the headers. Extra columns, including y and duration, are ignored. Use plain values, not formulas.")
        st.write("Optional full_name and phone_number appear only in the contact list. Store phone numbers as text with the country code. Use masked values like +7 700 XXX XX 01 for class.")
        st.code(", ".join(COLS),language=None,wrap_lines=True)
        st.write("Optional client_id can contain letters A–Z, numbers, dots, underscores and hyphens, starting with a letter or number. Use text for leading zeros.")
        st.write("campaign includes the planned call. For a first call use 1. Alternatively, replace campaign with calls_made, starting at 0.")
        st.write("No history? Set pdays = -1, previous = 0, poutcome = unknown. With history, use positive days and contact counts.")
        st.table(pd.DataFrame([{"Field":k,"Allowed":", ".join(v)} for k,v in OPTIONS.items()]+
                              [{"Field":k,"Allowed":f"{lo} to {hi} (whole numbers)"} for k,(lo,hi) in RANGES.items()]))
    upload=st.file_uploader("Upload clients · up to 500 rows",type=["csv","xlsx"],max_upload_size=2,key="batch_input")
    if upload is None:
        return
    data=upload.getvalue()
    digest=hashlib.sha256(data).hexdigest()
    try:
        records=read_table(data,upload.name)
    except UnicodeError:
        st.error("Save the CSV as UTF-8 or upload an Excel workbook.")
        return
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Cannot read the file. Use an unprotected .xlsx workbook or a UTF-8 CSV.")
        return
    valid,report=validate(records)
    errors=report[report.status!="OK"][["file_row","client_id","status"]]
    st.caption(f"{len(records)} records  ·  {len(valid)} ready  ·  {len(errors)} need correction")
    if len(errors):
        st.warning("Rows with errors will be listed without predictions. Correct them in the original file and upload again.")
        st.dataframe(errors,hide_index=True,width="stretch")
        st.download_button("Download error list",csv_bytes(errors),"errors.csv","text/csv",on_click="ignore")
    if valid.empty:
        return
    with st.expander("Preview first five valid records"):
        st.dataframe(valid.head(),hide_index=True,width="stretch")
    results = score(model, valid, report, ranked=True)
    st.subheader("All clients")
    a,b,c=st.columns(3)
    a.metric("Predicted Yes",int(results.prediction.eq("Yes").sum()))
    b.metric("Predicted No",int(results.prediction.eq("No").sum()))
    c.metric("Needs correction",len(errors))
    first = results.iloc[0]
    st.success(f"First in line  ·  {first.client_id}  ·  {first.probability_pct:.2f}% estimated chance of Yes")
    if results.client_id.duplicated().any():
        st.warning("Repeated IDs found. Check the original file rows before using the list. Each record is scored separately.")
    st.caption("Rank 1 has the highest estimated probability. Rows with errors appear last. A No prediction can still be wrong.")
    results = attach_contacts(results,records)
    st.subheader("Client contact")
    display = contact_panel(st,results[["rank","full_name","phone_number","probability_pct","prediction","client_id","file_row","status"]],digest)
    st.subheader("Ranked call list")
    st.dataframe(display,hide_index=True,width="stretch",height=min(490,39+35*len(results)),
        column_config={"rank":"Rank","full_name":"Client","phone_number":"Phone","call_status":"Call status","client_id":"Client ID","prediction":"Prediction",
                       "file_row":"Source row","status":"Status",
                       "probability_pct":st.column_config.ProgressColumn("P(Yes)",min_value=0,max_value=100,format="%.2f%%")})
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    a,b=st.columns(2)
    a.download_button("All rows · Excel",excel(display),"ranked_clients.xlsx",mime,width="stretch",on_click="ignore")
    b.download_button("All rows · CSV",csv_bytes(display),"ranked_clients.csv","text/csv",width="stretch",on_click="ignore")
    st.divider()
    st.subheader("Plan your calls")
    st.write("How many calls can you make? Download the first N valid rows from the ranking.")
    capacity = st.number_input("Calls available",min_value=1,max_value=len(valid),
                               value=min(10,len(valid)),step=1,key="slots_"+digest)
    shortlist = display.head(capacity)
    yes_count = int(shortlist.prediction.eq("Yes").sum())
    st.caption(f"{capacity} planned calls · {yes_count} predicted Yes · {capacity-yes_count} predicted No. The call limit does not change model predictions.")
    st.download_button(f"Download top {capacity} · Excel",excel(shortlist),f"top_{capacity}.xlsx",mime,
                       type="primary",width="stretch",on_click="ignore")
