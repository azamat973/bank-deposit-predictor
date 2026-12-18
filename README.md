# Team 67 · Term Deposit Predictor

## Windows және VS Code

1. ZIP архивін толық аш. Python 3.11 немесе 3.12 орнатылғанын тексер.
2. VS Code ішінде File → Open Folder арқылы app.py тұрған Team67_Final папкасын аш.
3. Terminal → New Terminal ішінен төмендегі команданы орында. Алғашқы орнатуға интернет керек.

~~~powershell
.\Run_Windows.bat
~~~

Қолмен іске қосу жолы

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Браузер ашылмаса, терминалдағы Local URL мекенжайына өт. Тоқтату үшін Ctrl+C бас.
Модель архивте бар. train_model.py іске қосу қажет емес. Ол тек модельді қайта оқытуға арналған және бастапқы bank-full.csv қажет етеді.

## Клиенттерге қоңырау шалу тізімі

Single client режимінде Predict батырмасын бас. Batch upload бөлімінде өзіңнің CSV немесе XLSX файлыңды жүкте. Ашық сайтқа тек ойдан құрастырылған мәліметтерді жүкте.

Міндетті бағандар

    age,job,marital,education,default,balance,housing,loan,contact,day,month,campaign,pdays,previous,poutcome

Қосымша бағандар — client_id, full_name, phone_number. Телефонды ел кодымен мәтін ретінде сақта. contact бағаны байланыс түріне арналған. Аты-жөні мен телефон нөмірі модельге берілмейді.

Find by name or ID арқылы клиентті таңда. Show phone numbers нөмірлердің кестеде және жүктелген файлдарда көрсетілуін басқарады. Нөмірді көшіру үшін көрсетілген код блогының көшіру батырмасын бас. Маскаланған демо нөмірлерінде қоңырау функциясы өшірілген. Ел кодымен жазылған толық тест нөмірінде Open dialer сілтемесі бар. Оны ашу үшін телефон қолданбасы керек. Қолданба автоматты түрде қоңырау шалмайды.

Call status өзгерістерін сақтау үшін Excel файлын жүктеп ал. Жаңа сессияда мәртебелер қалпына келмейді. Top N бастапқы ықтималдық ретіне сүйенеді, бұрын қоңырау шалынған жолдарды да қамтиды. Ескі файлдарда телефон бағаны болмаса, болжам бәрібір жасалады.

## How it works

Upload up to 500 records and 2 MB. Use synthetic data only on the public demo. Do not include names, account numbers or phone numbers. Use a unique anonymous client_id. Repeated IDs are flagged and each row is scored separately. Without an ID, the app uses a source row label. Use plain values in the first Excel worksheet or UTF-8 CSV. One row per client. See the in-app field guide for formats. Use campaign=1 for the first planned call or replace campaign with calls_made=0. No history means pdays=-1, previous=0 and poutcome=unknown.

The original Logistic Regression pipeline estimates P(Yes). Features are prepared in features.py. The app sorts unrounded scores from highest to lowest, retaining input order for ties. Errors are shown at the bottom and excluded from the shortlist. The call limit only controls the export. A high score does not guarantee subscription or measure the causal effect of a call. Test recall is 18.74%. A low score can miss a subscriber.

For Streamlit deployment, put app.py, batch.py, requirements.txt, features.py and model.joblib in the repository root. No CSV or Excel files are needed to start the app.

Dataset source: UCI Bank Marketing, https://doi.org/10.24432/C5K306
