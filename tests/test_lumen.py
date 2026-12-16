"""Comprehensive automated tests for LUMEN — AI Knowledge Intelligence Studio."""

import io
from unittest.mock import patch
import fitz
from PIL import Image

from app.services.ai_service import MissingAPIKeyError
from app.services.ocr_service import run_ocr
from app.services.transcript_service import (
    YouTubeValidationError,
    extract_youtube_video_id,
    parse_manual_transcript,
)


def _register_and_login(client, email="tester@lumen.ai", name="Test User"):
    resp = client.post(
        "/api/auth/register",
        json={"name": name, "email": email, "password": "securepassword123"},
    )
    if resp.status_code == 409:
        resp = client.post(
            "/api/auth/login",
            json={"email": email, "password": "securepassword123"},
        )
    assert resp.status_code in (200, 201)
    return resp


def _create_sample_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_health_and_landing_page(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    home = client.get("/")
    assert home.status_code == 200
    assert "Turn information into intelligence." in home.text


def test_auth_and_authorization_isolation(client):
    unauth = client.get("/api/dashboard/stats")
    assert unauth.status_code == 401

    _register_and_login(client, email="alice@lumen.ai", name="Alice")
    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["email"] == "alice@lumen.ai"


def test_youtube_url_validation_and_transcript_parsing():
    assert extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    for bad_url in ["http://127.0.0.1:8000/admin", "https://evil.com/watch?v=123", "not-a-url"]:
        try:
            extract_youtube_video_id(bad_url)
            assert False, f"Expected YouTubeValidationError for {bad_url}"
        except YouTubeValidationError:
            pass

    parsed = parse_manual_transcript("[00:00] Intro to Transformers\n[01:15] Self-Attention")
    assert len(parsed["segments"]) == 2
    assert parsed["segments"][1]["start"] == 75


def test_file_upload_validation_and_pdf_extraction(client):
    _register_and_login(client, email="bob@lumen.ai", name="Bob")

    # Unsupported extension
    bad = client.post(
        "/api/research/upload",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad.status_code == 400

    # Valid PDF extraction
    pdf_bytes = _create_sample_pdf_bytes(
        "Attention Is All You Need. We propose the Transformer architecture based solely on attention mechanisms."
    )
    good = client.post(
        "/api/research/upload",
        files={"file": ("transformer_paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert good.status_code == 201
    data = good.json()["document"]
    assert data["file_type"] == "pdf"
    assert data["page_count"] == 1
    assert data["chunk_count"] >= 1


def test_ai_missing_key_error_handling(client):
    _register_and_login(client, email="nokey@lumen.ai", name="NoKey")
    pdf_bytes = _create_sample_pdf_bytes("Sample research content for error handling test.")
    up = client.post(
        "/api/research/upload",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    doc_id = up.json()["document"]["id"]

    with patch("app.services.research_service.ai_service.generate_json", side_effect=MissingAPIKeyError("Missing key")):
        res = client.post(f"/api/research/analyze/{doc_id}")
        assert res.status_code == 503
        assert "Missing key" in res.json()["detail"]


def test_research_analysis_chat_study_and_export_workflow(client):
    _register_and_login(client, email="researcher@lumen.ai", name="Researcher")
    pdf_bytes = _create_sample_pdf_bytes(
        "Title: Quantum Graph Networks. Dataset: QM9. Result: 98.2% accuracy on molecular property prediction."
    )
    up = client.post(
        "/api/research/upload",
        files={"file": ("qgn.pdf", pdf_bytes, "application/pdf")},
    )
    doc_id = up.json()["document"]["id"]

    mock_research_json = {
        "sections": {
            "research_paper_overview": "Proposes Quantum Graph Networks [Page 1].",
            "dataset_information": "QM9 dataset [Page 1].",
            "results_and_performance": "98.2% accuracy [Page 1].",
        },
        "extraction": {
            "top_5_findings": [{"finding": "98.2% accuracy on QM9", "page_ref": "Page 1"}],
            "algorithms_used": ["Quantum Graph Network"],
        },
        "beginner_mode": {"simple_explanation": "A graph model for molecules."},
        "gap_finder": {"author_stated_gaps": ["Limited to small molecules"], "ai_suggested_directions": ["Scale to proteins"]},
        "knowledge_graph": {
            "nodes": [{"id": "root", "label": "QGN", "description": "Quantum Graph Network"}],
            "edges": [],
        },
    }

    with patch("app.services.research_service.ai_service.generate_json", return_value=mock_research_json):
        ana = client.post(f"/api/research/analyze/{doc_id}")
        assert ana.status_code == 200
        assert ana.json()["analysis"]["sections"]["dataset_information"] == "QM9 dataset [Page 1]."

    # RAG Chat
    with patch("app.services.rag_service.ai_service.generate_text", return_value="The paper uses QM9 [Page 1]."):
        chat = client.post(
            "/api/chat/message",
            json={"message": "What dataset is used?", "content_type": "research", "content_id": doc_id},
        )
        assert chat.status_code == 200
        assert "QM9" in chat.json()["message"]["content"]
        assert len(chat.json()["message"]["source_references"]) >= 1

    # Flashcards & CSV export
    mock_fc = {"title": "Flashcards", "cards": [{"id": 1, "topic": "Dataset", "front": "Which dataset?", "back": "QM9"}]}
    with patch("app.services.study_service.ai_service.generate_json", return_value=mock_fc):
        fc = client.post("/api/study/generate-flashcards", json={"source_type": "document", "source_id": doc_id, "count": 5})
        assert fc.status_code == 200
        mat_id = fc.json()["id"]

    csv_resp = client.post("/api/export/csv", json={"study_material_id": mat_id})
    assert csv_resp.status_code == 200
    assert b"QM9" in csv_resp.content

    # PDF export
    pdf_resp = client.post("/api/export/pdf", json={"source_type": "document", "source_id": doc_id})
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF")


def test_video_analysis_workflow(client):
    _register_and_login(client, email="video@lumen.ai", name="VideoUser")

    mock_video_json = {
        "main_topic": "Neural Networks",
        "estimated_reading_time": "3 min read",
        "overall_summary": "Explains backpropagation.",
        "smart_summary": {"summary_30s": "Short.", "summary_2m": "Med.", "detailed_summary": "Long.", "beginner_explanation": "Simple."},
        "important_highlights": [{"topic": "Backprop", "explanation": "Chain rule", "importance": "Core", "timestamp": "00:30", "seconds": 30}],
        "chapters": [{"timestamp": "00:00", "seconds": 0, "title": "Intro", "summary": "Start"}],
        "additional_intelligence": {"key_concepts": ["Gradient Descent"]},
        "knowledge_graph": {"nodes": [{"id": "root", "label": "NN", "description": "Neural Net"}], "edges": []},
    }

    with patch("app.routes.video.fetch_youtube_metadata", return_value={
        "video_id": "dQw4w9WgXcQ",
        "canonical_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "title": "Neural Networks Explained",
        "channel": "AI Academy",
        "thumbnail_url": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
        "duration": 120,
        "chapters": [],
    }), patch("app.services.video_service.ai_service.generate_json", return_value=mock_video_json):
        res = client.post(
            "/api/video/analyze",
            json={
                "video_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "manual_transcript": "[00:00] Welcome to Neural Networks\n[00:30] Backpropagation uses the chain rule",
            },
        )
        assert res.status_code == 200
        assert res.json()["video"]["title"] == "Neural Networks Explained"
        assert res.json()["analysis"]["main_topic"] == "Neural Networks"


def test_image_ocr_and_vision_pipeline(client, tmp_path):
    _register_and_login(client, email="vision@lumen.ai", name="VisionUser")
    img_path = tmp_path / "test.png"
    Image.new("RGB", (120, 60), color=(24, 34, 53)).save(img_path)

    # Verify run_ocr handles missing tesseract gracefully without crashing
    text, _avail = run_ocr(img_path)
    assert isinstance(text, str)

    buf = io.BytesIO()
    Image.new("RGB", (120, 60), color=(24, 34, 53)).save(buf, format="PNG")
    buf.seek(0)

    mock_vision = {
        "title": "Architecture Diagram",
        "image_type": "diagram",
        "image_description": "System block diagram",
        "extracted_text": "API -> DB",
        "main_observations": ["Clean separation"],
        "important_concepts": ["REST"],
        "step_by_step_explanation": ["Step 1: Request"],
        "diagram_or_chart_insights": "Linear flow",
        "key_takeaways": ["Modular"],
        "follow_up_questions": ["How does it scale?"],
    }

    with patch("app.services.ocr_service.ai_service.analyze_image", return_value=mock_vision):
        res = client.post(
            "/api/image/analyze",
            files={"file": ("diagram.png", buf.getvalue(), "image/png")},
        )
        assert res.status_code == 200
        assert res.json()["title"] == "Architecture Diagram"
