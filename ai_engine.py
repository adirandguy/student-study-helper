import os
from google import genai
from google.genai import types
from PIL import Image


def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable.")
    return genai.Client(api_key=api_key)


SUBJECT_TOPICS = {
    "Mathematics": [
        "Functions",
        "Equations & Inequalities",
        "Geometry",
        "Trigonometry",
        "Calculus / Derivatives",
        "Probability & Statistics",
    ],
    "English": [
        "Reading Comprehension",
        "Grammar",
        "Essay Writing",
        "Vocabulary",
    ],
    "History": [
        "Event Summaries",
        "Primary Source Analysis",
        "Key Figures & Timelines",
        "Cause & Effect",
    ],
    "Physics": [
        "Mechanics",
        "Electricity & Magnetism",
        "Optics & Waves",
        "Unit Conversions",
    ],
    "Literature": [
        "Poem Analysis",
        "Short Story Summary",
        "Literary Devices",
        "Character Analysis",
    ],
    "Computer Science": [
        "Algorithms",
        "Data Structures",
        "Python / Programming",
        "Time & Space Complexity",
    ],
}


def summarize_image(
    image: Image.Image, subject: str, topic: str, extra_notes: str = ""
) -> str:
    """Analyze a study image (textbook page, notes, worksheet) and return a structured summary."""
    client = get_client()
    prompt = f"""
You are a helpful open-source AI study assistant for students.
Selected subject: {subject}
Selected topic: {topic}
Additional notes from the student: {extra_notes if extra_notes else "None"}

Analyze the uploaded image and create a clear, well-structured study summary in English:
1. Title and core takeaway.
2. Key points, formulas, or definitions (bulleted).
3. Simple explanation of tricky concepts.
4. 2 quick practice questions for self-testing.
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[image, prompt],
    )
    return response.text


def chat_with_tutor(
    history: list, user_message: str, subject: str, topic: str
) -> str:
    """Run a multi-turn tutoring chat scoped to the chosen subject and topic."""
    client = get_client()
    system_instruction = (
        f"You are a patient, clear tutor helping a student with {subject}, "
        f"specifically focusing on {topic}. "
        "Explain concepts step by step with short examples rather than just giving a final answer."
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
            temperature=0.6,
        ),
    )
    return response.text
