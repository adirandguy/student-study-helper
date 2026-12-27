import os
from google import genai
from google.genai import types
from PIL import Image

# הגדרת ה-Client של ה-AI
# שים לב: לא כותבים את המפתח (API Key) ישירות בקוד שמעלים ל-GitHub!
# הקוד קורא אותו ממשתנה סביבה בשם GEMINI_API_KEY
def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")
    return genai.Client(api_key=api_key)

# מיפוי של מקצועות ותתי-נושאים כדי שהמערכת תשאל בצורה ממוקדת
SUBJECT_TOPICS = {
    "מתמטיקה": ["פונקציות", "משוואות ואי-שוויונות", "גיאומטריה", "טריגונומטריה", "חדו\"א / נגזרות", "הסתברות"],
    "אנגלית": ["הבנת הנקרא (Unseen)", "דקדוק (Grammar)", "כתיבת חיבור", "אוצר מילים"],
    "היסטוריה": ["סיכום אירועים", "שאלות מקור", "תאריכים ודמויות מפתח", "ניתוח סיבה ותוצאה"],
    "פיזיקה": ["מכניקה", "חשמל ומגנטיות", "אופטיקה וגלים", "המרת יחידות"],
    "ספרות": ["ניתוח שיר", "סיכום סיפור קצר", "אמצעים אומנותיים", "ניתוח דמויות"],
    "מדעי המחשב": ["אלגוריתמים", "מבני נתונים", "Python / תכנות", "סיבוכיות"]
}

def summarize_image(image: Image.Image, subject: str, topic: str, extra_notes: str = "") -> str:
    """
    מקבל תמונה של דף עבודה, סיכום או עמוד מספר ומחזיר סיכום ממוקד בעברית.
    """
    client = get_client()
    prompt = f"""
אתה עוזר לימודי אישי לתלמידים.
התלמיד בחר במקצוע: {subject}
תת-נושא: {topic}
הערות נוספות מהתלמיד: {extra_notes if extra_notes else "אין"}

נתח את התמונה המצורפת וצור סיכום ברור, מסודר ונוח ללמידה בעברית:
1. כותרת ורעיון מרכזי.
2. נקודות עיקריות / נוסחאות / הגדרות חשובות (בנקודות).
3. הסבר קצר ופשוט לחלקים המורכבים.
4. 2 שאלות תרגול קצרות לבדיקה עצמית.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[image, prompt]
    )
    return response.text

def chat_with_tutor(history: list, user_message: str, subject: str, topic: str) -> str:
    """
    מנהל שיחה רציפה עם עוזר AI שמותאם למקצוע ולנושא שנבחרו.
    """
    client = get_client()
    system_instruction = (
        f"אתה מורה פרטי סבלני וברור שעוזר לתלמיד ב-{subject}, "
        f"ובמיוחד בנושא: {topic}. "
        "ענה בעברית פשוטה, השתמש בדוגמאות קצרות, ואל תיתן רק תשובה סופית — הסבר את הדרך."
    )

    formatted_contents = []
    for msg in history:
        role = "user" if msg["role"] == "user" else "model"
        formatted_contents.append(
            types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])])
        )
    formatted_contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=formatted_contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.6
        )
    )
    return response.text
