# مشروع تنقيب بيانات — Starter 2025

> هيكل جاهز يحقق متطلبات المشروع المذكورة في *ملف التعليمات*، مع سكربتات منفصلة لكل خوارزمية.

## المتطلبات (ملخّص)
- **تحميل قاعدة بيانات** بها **≥ 2000 سجل** (جدولية للتصنيف/العنقدة، ومعاملات لـ Apriori).
- **تنظيف وتحويل البيانات** (إزالة المكرّر، تعويض المفقود، ترميز فئوي OneHot…).
- **استكشاف بصري/جدولي** وحفظ المخرجات في مجلد `reports/`.
- **اختيار الميزات** (إن رغبت) عبر تعديل التحضير المسبق.
- **تنفيذ جميع الخوارزميات** كلٌّ في ملف مستقل:
  - `src/models/apriori_rules.py` (قواعد الارتباط)
  - `src/models/decision_tree.py`
  - `src/models/naive_bayes.py`
  - `src/models/kmeans.py`
- **تدريب وتقييم** وإخراج تقارير نصية/صور داخل `reports/`.

## التجهيز
1) ثبّت المتطلبات:
```bash
python -m pip install -r requirements.txt
```
2) جهّز بياناتك:
   - **تصنيف/عنقدة**: ضع ملفك الجدولي في `data/raw.csv` وتأكد أن عمود الهدف اسمه كما في `src/configs.py -> TARGET_COLUMN`.
   - **Apriori**: ضع ملف معاملات في `data/transactions.csv`، كل سطر عملية شراء، والعناصر مفصولة بفواصل:
     ```
     milk,bread,eggs
     bread,cheese
     ```

## التشغيل السريع
```bash
python -m src.eda
python -m src.preprocess
python -m src.models.decision_tree
python -m src.models.naive_bayes
python -m src.models.kmeans
python -m src.models.apriori_rules   # لو جهزت transactions.csv
```

## أين النتائج؟
- صور وتقارير EDA داخل `reports/` (مثل `eda_overview.txt`, `eda_<col>.png`)
- تقارير النماذج:
  - `reports/decision_tree.txt` + صورة شجرة القرار `decision_tree_tree.png`
  - `reports/naive_bayes.txt`
  - `reports/kmeans.txt`
  - `reports/apriori_rules.csv`

## ملاحظات مهمة
- غيّر الإعدادات في `src/configs.py` (عدد عنقود KMeans، دعم Apriori…).
- الملفات لا تفترض مجموعة بيانات محدّدة؛ قد تحتاج لضبط الأعمدة أو الهدف حسب بياناتك.
- لتجارب اختيار ميزات، يمكنك تعديل بايبلان `basic_clean_transform` في `src/utils/preprocessing.py` أو إضافة ملف جديد.

بالتوفيق! ✨



start ./reports/summary.html