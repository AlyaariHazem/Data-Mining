# -*- coding: utf-8 -*-
"""إعدادات المشروع (عدّل ما يلزم)"""
TARGET_COLUMN = "target"           # اسم عمود الهدف في البيانات المصنَّفة (Classification)
TEST_SIZE = 0.2                    # نسبة الاختبار
RANDOM_STATE = 42                  # ثابت العشوائية
K_CLUSTERS = 4                     # عدد العناقيد لخوارزمية K-Means

# إعدادات Apriori
MIN_SUPPORT = 0.03                 # أقل دعم
METRIC = "lift"                    # معيار تقييم القواعد
MIN_THRESHOLD = 1.0                # الحد الأدنى للمعيار
