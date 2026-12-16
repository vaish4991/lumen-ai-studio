"""Smart Study Workspace service: Notes, Flashcards, Quizzes, and Revision Sheets."""

from typing import Any, Optional

from app.services.ai_service import ai_service, wrap_untrusted_source


def generate_smart_notes(
    title: str,
    source_text: str,
    style: str = "detailed",
    provider_override: Optional[str] = None,
) -> dict[str, Any]:
    """Generate structured study notes in the requested style."""
    style_map = {
        "short": "concise high-yield short notes",
        "detailed": "comprehensive, well-structured detailed notes",
        "exam_oriented": "exam-oriented notes highlighting definitions, key points, and likely exam questions",
        "bullet_point": "crisp hierarchical bullet-point notes",
        "topic_wise": "topic-by-topic organized study notes",
    }
    style_desc = style_map.get(style, style_map["detailed"])
    wrapped = wrap_untrusted_source("study_source", source_text[:18000])

    prompt = (
        f"Source Title: {title}\n"
        f"{wrapped}\n\n"
        f"Create {style_desc} from the source above.\n"
        "Return JSON:\n"
        "{\n"
        '  "style": "' + style + '",\n'
        '  "title": "Study Notes: ' + title + '",\n'
        '  "sections": [\n'
        '    {"heading": "Topic Heading", "points": ["point 1", "point 2"], "summary": "Key takeaway"}\n'
        "  ],\n"
        '  "markdown": "Full clean Markdown version of the notes"\n'
        "}"
    )
    return ai_service.generate_json(
        prompt=prompt,
        system_instruction="You are LUMEN Study Coach. Ground all notes strictly in the provided source.",
        temperature=0.25,
        provider_override=provider_override,
    )


def generate_flashcards(
    title: str,
    source_text: str,
    count: int = 10,
    provider_override: Optional[str] = None,
) -> dict[str, Any]:
    """Generate Q&A flashcards from source content."""
    count = max(4, min(25, count))
    wrapped = wrap_untrusted_source("flashcard_source", source_text[:18000])
    prompt = (
        f"Source Title: {title}\n"
        f"{wrapped}\n\n"
        f"Generate {count} high-value question-and-answer flashcards.\n"
        "Return JSON:\n"
        "{\n"
        '  "title": "Flashcards: ' + title + '",\n'
        '  "cards": [\n'
        '    {"id": 1, "topic": "Concept", "front": "Clear question", "back": "Concise accurate answer"}\n'
        "  ]\n"
        "}"
    )
    return ai_service.generate_json(
        prompt=prompt,
        system_instruction="You are LUMEN Study Coach. Create accurate, testable flashcards grounded in the source.",
        temperature=0.25,
        provider_override=provider_override,
    )


def generate_quiz(
    title: str,
    source_text: str,
    difficulty: str = "medium",
    count: int = 8,
    provider_override: Optional[str] = None,
) -> dict[str, Any]:
    """Generate a mixed-format AI quiz (MCQ, True/False, Fill in the blank, Short answer)."""
    count = max(4, min(20, count))
    diff = difficulty.lower() if difficulty.lower() in ("easy", "medium", "hard") else "medium"
    wrapped = wrap_untrusted_source("quiz_source", source_text[:18000])

    prompt = (
        f"Source Title: {title}\n"
        f"Difficulty: {diff}\n"
        f"{wrapped}\n\n"
        f"Generate {count} quiz questions mixing mcq, true_false, fill_blank, and short_answer.\n"
        "Return JSON:\n"
        "{\n"
        '  "title": "Quiz: ' + title + '",\n'
        '  "difficulty": "' + diff + '",\n'
        '  "questions": [\n'
        "    {\n"
        '      "id": 1,\n'
        '      "type": "mcq | true_false | fill_blank | short_answer",\n'
        '      "topic": "Topic name",\n'
        '      "question": "Question text",\n'
        '      "options": ["Option A", "Option B", "Option C", "Option D"],\n'
        '      "correct_answer": "Exact correct option or answer",\n'
        '      "explanation": "Why this answer is correct"\n'
        "    }\n"
        "  ]\n"
        "}"
    )
    return ai_service.generate_json(
        prompt=prompt,
        system_instruction="You are LUMEN Quiz Engine. Every question and answer must be grounded in the source.",
        temperature=0.25,
        provider_override=provider_override,
    )


def generate_revision_sheet(
    title: str,
    source_text: str,
    provider_override: Optional[str] = None,
) -> dict[str, Any]:
    """Generate a condensed Revision Mode sheet."""
    wrapped = wrap_untrusted_source("revision_source", source_text[:18000])
    prompt = (
        f"Source Title: {title}\n"
        f"{wrapped}\n\n"
        "Generate a condensed Revision Sheet JSON:\n"
        "{\n"
        '  "title": "Revision Sheet: ' + title + '",\n'
        '  "important_definitions": [{"term": "...", "definition": "..."}],\n'
        '  "formulas": [{"formula": "...", "meaning": "..."}],\n'
        '  "key_facts": ["fact 1"],\n'
        '  "important_concepts": ["concept 1"],\n'
        '  "common_mistakes": ["mistake 1"],\n'
        '  "test_questions": [{"question": "...", "answer": "..."}]\n'
        "}"
    )
    return ai_service.generate_json(
        prompt=prompt,
        system_instruction="You are LUMEN Revision Architect. Ground all items in the source.",
        temperature=0.2,
        provider_override=provider_override,
    )
