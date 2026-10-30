<div dir="rtl">

# הגדרת ניסויי Benchmark – שבוע 1

## 1. מטרת ה-Benchmark

מטרת ה-Benchmark היא להשוות מספר שיטות להסקת חמש תכונות ה-Big Five מתוך טקסטים של משתמשים.

בשלב ה-Benchmark כל משתמש יקבל תחזית נפרדת של חמש תכונות האישיות, משום שב-PANDORA קיים Ground Truth ברמת המשתמש. התחזיות האישיות משמשות כאן לצורך **ולידציה של השיטות בלבד**.

בהמשך הפרויקט, לאחר בחירת שיטה תקפה, המטרה המרכזית היא להשתמש בציונים המתקבלים כדי לבצע **ניתוח והשוואה ברמת קבוצות אוכלוסייה**, ולא לאפיין משתמשים בודדים כמטרה בפני עצמה.

כל השיטות יקבלו ככל האפשר את אותו מידע על המשתמש ויחזירו חמישה ציונים:

- Openness
- Conscientiousness
- Extraversion
- Agreeableness
- Neuroticism

ה-Dataset הראשי ל-Validation יהיה **PANDORA**, מכיוון שהוא כולל ציוני Big Five המבוססים על דיווח עצמי ולכן מספק Ground Truth להשוואה.

---

## 2. הכנת PANDORA ל-Benchmark

### בעיה בפיצולים המקוריים

בבדיקה של `train_set.csv`, `val_set.csv` ו-`eval_set.csv` נמצאה דליפת מידע משמעותית בין הפיצולים.

בפרט:

- קיימים רק 99 וקטורי Big Five ייחודיים בכ-20,000 שורות.
- כ-80% מטקסטי ה-Validation וה-Evaluation מופיעים גם ב-Train.
- בכ-75% מהמקרים גם הטקסט וגם התוויות זהים לשורה ב-Train.
- אין מזהה משתמש בקבצי הפיצולים.

לכן **לא נשתמש בפיצולים המקוריים**.

### יחידת הניסוי

לצורך ה-Validation ב-PANDORA, כל דוגמה ב-Benchmark תייצג **משתמש אחד**, המורכב ממספר טקסטים שכתב.

הבחירה ברמת משתמש נדרשת מכיוון שציוני ה-Big Five ב-PANDORA שייכים למשתמש ולא לתגובה בודדת.

חשוב להדגיש שזהו **מבנה ה-Benchmark לצורך בדיקת השיטות**, ולא שינוי במטרת המחקר הכללית, שבה נרצה בהמשך להשוות מאפיינים פסיכולוגיים בין קבוצות אוכלוסייה.

נשתמש ב:

- `author_profiles.csv` עבור ציוני האישיות.
- `all_comments_since_2015.csv` עבור טקסטי המשתמשים.

---

## 3. סינון משתמשים וטקסטים

ב-PANDORA נמצאו 1,568 משתמשים עם ציונים מלאים לכל חמש תכונות ה-Big Five.

### סינון תוויות

יוסרו משתמשים שהציונים שלהם מבוססים על:

`type == description`

בחלק ממקרים אלה תיאורים מילוליים הומרו לערכים גסים כגון 15, 50 ו-85, ולכן הם נחשבים Ground Truth פחות מדויק.

### סינון טקסט

יישמרו:

- תגובות באנגלית בלבד.
- תגובות של לפחות 5 מילים.

יוסרו:

- `[deleted]`
- `[removed]`
- תגובות ריקות.
- כפילויות מדויקות של אותו משתמש.

Metadata כגון שם משתמש, subreddit, flair, גיל ומגדר לא יוזנו למודלים.

---

## 4. מניעת Personality Leakage

נמצא שחלק משמעותי מהתגובות מגיע מקהילות הממוקדות באישיות וב-MBTI, כגון:

- `mbti`
- `INTP`
- `ENTP`
- `INFJ`
- `INTJ`
- `INFP`

כאשר קהילות אלה נשארות, כ-32.9% מהמשתמשים כוללים בדגימת הטקסט לפחות אזכור אישיות מפורש.

לאחר הסרת הקהילות הנתון יורד לכ-13.5%, במחיר של כ-4% מהמשתמשים בלבד.

### החלטה

תגובות מקהילות שעוסקות באופן ישיר באישיות יוסרו מה-Benchmark הראשי.

המטרה היא שהמודל יסיק אישיות מתוך הטקסט, ולא מרמזים מפורשים כמו:

`I am an INTP`

ניתן בהמשך להשאיר גרסה עם הקהילות כניסוי Ablation.

---

## 5. כמות טקסט למשתמש

לאחר הסינון נשארים כ-1,156 משתמשים עם לפחות 1,000 מילים שמישות.

### החלטה

ה-Benchmark הראשי ישתמש בכ-**1,000 מילים לכל משתמש**.

התגובות יידגמו בצורה אקראית עם Random Seed קבוע, תוך שמירה על תגובות שלמות עד הגעה לכ-1,000 מילים.

בחירה זו:

- משאירה אוכלוסייה גדולה יחסית.
- מתאימה גם למודלים קטנים.
- מאפשרת Few-shot בלי Prompt גדול מדי.
- מספקת לכל השיטות כמות מידע דומה.

---

## 6. חלוקת הנתונים

הפיצול יבוצע ברמת המשתמש:

- **Train – 70%**
- **Validation – 15%**
- **Test – 15%**

אותו משתמש לא יוכל להופיע ביותר מפיצול אחד.

ה-Test Set לא ישמש לבחירת Prompts או Hyperparameters.

בנוסף נבדוק שהתפלגות ציוני האישיות ומקורות השאלונים דומה בין שלושת הפיצולים.

---

# 7. מודלי LLM

נרצה להשוות בין מודל קטן למודל גדול יותר שניתן להריץ עצמאית וללא API בתשלום.

## Small LLM – Qwen3-4B

המועמד שנבחר הוא:

**Qwen3-4B**

יתרונות:

- כ-4B פרמטרים.
- רישיון Apache 2.0.
- ניתן להרצה מקומית.
- Context מספיק גדול עבור הניסוי.
- מאפשר השוואה למודל גדול יותר מאותה משפחה.

### בדיקת חומרה

המודל נבדק בפועל על:

**NVIDIA GTX 1080 Ti – 11GB VRAM**

באמצעות 4-bit NF4 Quantization.

עם קלט של כ-1,038 מילים:

- המודל נטען בהצלחה.
- Peak VRAM היה מתחת ל-4.5GB.
- נוצר פלט JSON תקין.
- זמן Generation היה כ-14.5 שניות.

לכן Qwen3-4B נמצא מתאים למשאבי החישוב הזמינים.

### חלופות

- Phi-3.5 Mini Instruct
- Llama 3.2 3B Instruct

---

## Large LLM – Qwen3-8B

המועמד המועדף:

**Qwen3-8B**

היתרון המרכזי הוא שניתן להשוות אותו ל-Qwen3-4B תוך שמירה על אותה משפחת מודלים.

המודל צפוי לרוץ ב-4-bit Quantization.

**סטטוס:** עדיין נדרשת בדיקת Feasibility על ה-GPU הזמין.

### חלופות

- Llama 3.1 8B Instruct
- Mistral 7B Instruct v0.3

---

# 8. ניסוי Zero-shot

המודל יקבל:

- כ-1,000 מילים של משתמש.
- הגדרה קצרה של חמש תכונות ה-Big Five.
- הוראה להחזיר חמישה ציונים בטווח 0–100.

לא יינתנו דוגמאות מתויגות.

הפלט יהיה JSON בלבד:

```json
{
  "openness": 0,
  "conscientiousness": 0,
  "extraversion": 0,
  "agreeableness": 0,
  "neuroticism": 0
}
```

### הגדרות

- Temperature: 0
- Sampling: disabled
- Thinking/Reasoning mode: disabled
- Max output: כ-150 tokens
- Output scale: 0–100

---

# 9. ניסוי Few-shot

Few-shot ישתמש באותו Prompt בסיסי, אך לפני משתמש היעד יוצגו **3 משתמשים מתויגים**.

כל דוגמה תכלול:

- טקסט.
- חמשת ציוני ה-Big Five האמיתיים.

הדוגמאות:

- יילקחו מה-Train בלבד.
- יהיו קבועות לכל משתמשי Validation/Test.
- ייבחרו כך שייצגו אזורים שונים במרחב חמש התכונות.

אפשר לבחור אותן באמצעות K-Means על וקטורי ה-Big Five ולבחור משתמש הקרוב לכל אחד משלושה Centroids.

---

# 10. Baseline – TF-IDF + Ridge Regression

Pipeline:

**User text → TF-IDF → Ridge Regression → Big Five**

הגדרות:

- Word-level TF-IDF.
- Unigrams + Bigrams.
- `min_df=2`
- `max_df=0.95`
- עד 50,000 Features.

ייבנה Ridge Regression נפרד לכל אחת מחמש התכונות.

ייבדקו:

`alpha = {0.1, 1, 10, 100}`

והערך ייבחר על Validation בלבד.

---

# 11. Baseline – Embeddings + Ridge Regression

Pipeline:

**User text → Embedding → Ridge Regression → Big Five**

מודל ה-Embedding המועדף:

**gte-base-en-v1.5**

הוא מאפשר ייצוג סמנטי צפוף של טקסט המשתמש וניתן להרצה מקומית.

### חלופות

- BGE-small-en-v1.5
- E5-base-v2
- all-MiniLM-L6-v2

גם כאן ייבנה Ridge Regression נפרד לכל Trait.

---

# 12. NLI

מודל NLI מועדף:

**DeBERTa-v3-base-mnli-fever-anli**

השיטה לא תאומן על ציוני האישיות של PANDORA.

עבור כל משתמש נבדוק התאמה בין הטקסט לבין Statements מתוך שאלון Big Five.

### שאלון

נשתמש ב:

**IPIP 50-item Big Five Factor Markers**

הכולל 10 פריטים לכל תכונה.

### חישוב ציון

לכל Item:

`Evidence = P(entailment) - P(contradiction)`

לאחר מכן נמפה את התוצאה לטווח 0–100.

Reverse Items יחושבו בכיוון ההפוך.

עשרת הפריטים של כל Trait יאוחדו לציון אחד.

עבור Emotional Stability:

`Neuroticism = 100 - Emotional Stability`

### חלופות למודל NLI

- BART-large-MNLI
- RoBERTa-large-MNLI

---

# 13. מדדי הערכה

## מדד ראשי

**Pearson Correlation**

הקורלציה בין תחזית המודל לבין ה-Ground Truth תחושב לכל Trait בנפרד.

ציון ה-Benchmark הראשי יהיה:

**Macro-average Pearson across the five traits**

כלומר ממוצע חמש הקורלציות.

## מדדים נוספים

- Spearman Correlation
- MAE
- RMSE

MAE מאפשר גם פרשנות אינטואיטיבית של מספר נקודות הטעות הממוצע מתוך 100.

---

# 14. ניסויי ה-Benchmark

| שיטה | מודל | אימון על PANDORA |
|---|---|---|
| TF-IDF + Ridge | Ridge Regression | כן |
| Embeddings + Ridge | GTE + Ridge | כן |
| NLI | DeBERTa + IPIP | לא |
| Small LLM Zero-shot | Qwen3-4B | לא |
| Small LLM Few-shot | Qwen3-4B | 3 דוגמאות |
| Large LLM Zero-shot | Qwen3-8B* | לא |
| Large LLM Few-shot | Qwen3-8B* | 3 דוגמאות |

\* בכפוף לבדיקת Feasibility על ה-GPU.

---

# 15. תיעוד ההרצות

לכל Run יתועדו:

- Model + version.
- Dataset split.
- Prompt version.
- מספר מילים למשתמש.
- Random seed.
- Hyperparameters.
- Generation parameters.
- GPU.
- זמן הרצה.
- מספר פלטי JSON לא תקינים.
- Pearson.
- Spearman.
- MAE.
- RMSE.

המטרה היא לאפשר שחזור מלא של כל ניסוי.

---

# 16. סטטוס בסוף שבוע 1

הוגדרו:

- Dataset ו-Ground Truth.
- פרוטוקול ניקוי ודגימת טקסט.
- חלוקת הנתונים.
- Small/Large LLM candidates.
- Zero-shot ו-Few-shot.
- שני Baselines מפוקחים.
- שיטת NLI.
- מדדי הערכה.
- פורמט תיעוד אחיד.

Qwen3-4B נבדק בפועל ונמצא מתאים לחומרה הזמינה.

הנקודה היחידה שנותרה לאימות לפני קיבוע סופי של בחירת המודלים היא בדיקת Qwen3-8B על ה-GPU.

</div>