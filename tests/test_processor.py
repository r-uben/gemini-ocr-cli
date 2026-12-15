"""Tests for OCR processor module."""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gemini_ocr.config import Config
from gemini_ocr.processor import OCRProcessor, OCRResult


class TestOCRResult:
    """Tests for OCRResult dataclass."""

    def test_success_true(self):
        result = OCRResult(
            file_path=Path("test.pdf"),
            pages=["Extracted content"],
            success=True,
            processing_time=1.0,
        )
        assert result.success is True
        assert result.text == "Extracted content"
        assert result.page_count == 1

    def test_success_false(self):
        result = OCRResult(
            file_path=Path("test.pdf"),
            pages=[],
            success=False,
            error="Processing failed",
            processing_time=1.0,
        )
        assert result.success is False
        assert result.error == "Processing failed"


class TestOCRProcessor:
    """Tests for OCRProcessor class."""

    @pytest.fixture
    def processor(self, mock_config, mock_genai_client):
        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_genai.Client.return_value = mock_genai_client
            processor = OCRProcessor(mock_config)
            processor.client = mock_genai_client
            return processor

    def test_init_creates_client(self, mock_config):
        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            OCRProcessor(mock_config)
            mock_genai.Client.assert_called_once_with(api_key=mock_config.api_key)

    def test_init_raises_without_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            env = {
                k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")
            }
            with patch.dict(os.environ, env, clear=True):
                config = Config()
                config.api_key = ""
                with pytest.raises(ValueError, match="API key not set"):
                    OCRProcessor(config)

    def test_process_image(self, processor, sample_image):
        result = processor.process_image(sample_image)
        assert result.success
        assert "Extracted text" in result.text

    def test_process_image_with_custom_prompt(self, processor, sample_image):
        processor.process_image(sample_image, custom_prompt="Extract only numbers")
        assert processor.client.models.generate_content.called

    def test_process_pdf(self, processor, sample_pdf):
        result = processor.process_pdf(sample_pdf, show_progress=False)
        assert result.file_path == sample_pdf
        assert isinstance(result.text, str)

    def test_process_file_detects_image(self, processor, sample_image):
        with patch.object(processor, "process_image") as mock_process:
            mock_process.return_value = OCRResult(
                file_path=sample_image, pages=["content"], success=True, processing_time=0.1
            )
            processor.process_file(sample_image)
            mock_process.assert_called_once()

    def test_process_file_detects_pdf(self, processor, sample_pdf):
        with patch.object(processor, "process_pdf") as mock_process:
            mock_process.return_value = OCRResult(
                file_path=sample_pdf, pages=["content"], success=True, processing_time=0.1
            )
            processor.process_file(sample_pdf)
            mock_process.assert_called_once()

    def test_process_file_raises_for_unsupported(self, processor, tmp_path):
        unsupported = tmp_path / "test.xyz"
        unsupported.touch()
        with pytest.raises(ValueError, match="Unsupported file type"):
            processor.process_file(unsupported)

    def test_is_retryable_rate_limit(self):
        assert OCRProcessor._is_retryable(Exception("429 rate limit"))

    def test_is_retryable_server_error(self):
        assert OCRProcessor._is_retryable(TimeoutError("timed out"))

    def test_is_retryable_not_retryable(self):
        assert not OCRProcessor._is_retryable(ValueError("invalid input"))


class TestOCRProcessorNative:
    """Tests for native whole-PDF processing (the DEFAULT 'auto' path)."""

    @pytest.fixture
    def processor(self, mock_config, mock_genai_client):
        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_genai.Client.return_value = mock_genai_client
            processor = OCRProcessor(mock_config)
            processor.client = mock_genai_client
            return processor

    def test_native_is_default_single_call(self, processor, sample_pdf):
        # Default mode is "auto": whole-PDF = ONE Gemini call. A complete response
        # (one marker per actual page + terminal sentinel) must NOT trigger
        # fallback => exactly 1 call.
        from tests.conftest import make_gemini_response

        processor.client.models.generate_content.return_value = make_gemini_response(
            "## Page 1\n\nFirst page text.\n\n## Page 2\n\nSecond page text.\n\n<!-- OCR-END -->"
        )
        result = processor.process_pdf(sample_pdf, show_progress=False)
        assert result.success
        assert result.mode == "whole_pdf"
        assert result.fell_back_from_whole_pdf is False
        assert processor.client.models.generate_content.call_count == 1
        # Uploaded once via the Files API, then deleted (no leak).
        assert processor.client.files.upload.call_count == 1
        assert processor.client.files.delete.call_count == 1

    def test_native_splits_response_on_page_markers(self, processor, sample_pdf):
        from tests.conftest import make_gemini_response

        processor.client.models.generate_content.return_value = make_gemini_response(
            "## Page 1\n\nAlpha content.\n\n## Page 2\n\nBeta content.\n\n<!-- OCR-END -->"
        )
        result = processor.process_pdf(sample_pdf, show_progress=False)
        assert result.success
        assert result.page_count == 2
        assert "Alpha content." in result.pages[0]
        assert "Beta content." in result.pages[1]
        # Marker lines are dropped (contract re-adds canonical headers).
        assert "## Page" not in result.pages[0]
        # The completeness sentinel must NOT leak into any saved page body.
        assert "OCR-END" not in result.pages[1]

    def test_whole_pdf_no_markers_falls_back_to_single_page(self, processor, sample_pdf):
        # In forced whole_pdf mode (no fallback), an unsplittable blob is kept as
        # one page rather than discarded.
        from tests.conftest import make_gemini_response

        processor.client.models.generate_content.return_value = make_gemini_response(
            "Just one undivided blob with no page markers."
        )
        result = processor.process_pdf(sample_pdf, show_progress=False, mode="whole_pdf")
        assert result.success
        assert result.page_count == 1
        assert result.mode == "whole_pdf"
        assert "undivided blob" in result.pages[0]
        # No fallback in forced whole_pdf mode: a single whole-PDF call only.
        assert processor.client.models.generate_content.call_count == 1

    def test_custom_prompt_native_still_enforces_page_markers(self, processor, sample_pdf):
        # MEDIUM fix: a custom --prompt in the native path must still carry the
        # ## Page N boundary instruction, so a multi-page PDF is NOT recorded as
        # one page. Capture the prompt the model received and assert the marker
        # instruction was appended.
        from tests.conftest import make_gemini_response

        seen = {}

        def gen(*args, **kwargs):
            # contents = [prompt, *parts]; prompt is the first positional content.
            contents = kwargs.get("contents") or (args[0] if args else None)
            if contents:
                seen["prompt"] = contents[0]
            return make_gemini_response("## Page 1\n\nP1\n\n## Page 2\n\nP2")

        processor.client.models.generate_content.side_effect = gen
        result = processor.process_pdf(
            sample_pdf, show_progress=False, mode="whole_pdf", custom_prompt="My custom prompt"
        )
        assert "My custom prompt" in seen["prompt"]
        assert "## Page N" in seen["prompt"]
        # The 2-page PDF is recovered as 2 pages, not silently collapsed to 1.
        assert result.page_count == 2
        assert result.mode == "whole_pdf"

    def test_native_empty_response_is_failure(self, processor, sample_pdf):
        # An empty extraction raises in _extract_text -> caught -> FAILED.
        processor.client.models.generate_content.side_effect = RuntimeError(
            "Empty response: finish_reason=STOP"
        )
        result = processor.process_pdf(sample_pdf, show_progress=False, mode="whole_pdf")
        assert not result.success
        assert result.page_count == 0
        assert result.status.value == "failed"
        assert result.mode == "whole_pdf"

    def test_upload_failed_state_deletes_orphan_remote_file(self, processor, sample_pdf):
        # MEDIUM fix: when the Files-API upload ends in FAILED state, the remote
        # object it created must be deleted (the caller's finally never sees it
        # because _upload_file did not return it).
        failed_file = MagicMock()
        failed_file.name = "files/orphan-id"
        failed_file.state = "FAILED"
        processor.client.files.upload.return_value = failed_file

        result = processor.process_pdf(sample_pdf, show_progress=False, mode="whole_pdf")
        assert not result.success
        # The orphan remote file was deleted exactly once, by name.
        processor.client.files.delete.assert_any_call(name="files/orphan-id")

    def test_uses_per_page_when_config_mode_set(self, mock_config, mock_genai_client, sample_pdf):
        # config.pdf_mode="per_page" must route process_pdf to the per-page path.
        mock_config.pdf_mode = "per_page"
        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_genai.Client.return_value = mock_genai_client
            processor = OCRProcessor(mock_config)
            processor.client = mock_genai_client
        result = processor.process_pdf(sample_pdf, show_progress=False)
        # Per-page on the 2-page sample => 2 calls, no Files-API upload.
        assert result.page_count == 2
        assert result.mode == "per_page"
        assert processor.client.models.generate_content.call_count == 2
        assert processor.client.files.upload.call_count == 0


class TestOCRProcessorAutoFallback:
    """Tests for auto-mode truncation detection + per-page fallback."""

    @pytest.fixture
    def processor(self, mock_config, mock_genai_client):
        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_genai.Client.return_value = mock_genai_client
            processor = OCRProcessor(mock_config)
            processor.client = mock_genai_client
            return processor

    def test_fallback_on_max_tokens_finish_reason(self, processor, sample_pdf):
        # Whole-PDF returns a length-limited finish reason -> auto-fallback.
        from tests.conftest import make_gemini_response

        first = {"done": False}

        def gen(*args, **kwargs):
            if not first["done"]:
                first["done"] = True
                # Whole-PDF call: a complete-looking 2-page blob, but cut off.
                resp = make_gemini_response("## Page 1\n\nA\n\n## Page 2\n\nB (truncated")
                resp.candidates[0].finish_reason = "MAX_TOKENS"
                return resp
            # Subsequent per-page calls succeed.
            return make_gemini_response("per-page text")

        processor.client.models.generate_content.side_effect = gen
        result = processor.process_pdf(sample_pdf, show_progress=False)  # auto (default)
        assert result.success
        assert result.mode == "per_page"
        assert result.fell_back_from_whole_pdf is True
        # 1 whole-PDF call + 2 per-page calls = 3.
        assert processor.client.models.generate_content.call_count == 3

    def test_fallback_on_page_shortfall(self, processor, sample_pdf):
        # Whole-PDF returns markers for only 1 of the 2 pages -> auto-fallback.
        from tests.conftest import make_gemini_response

        first = {"done": False}

        def gen(*args, **kwargs):
            if not first["done"]:
                first["done"] = True
                # Only ONE page marker for a 2-page PDF (tail dropped), STOP finish.
                return make_gemini_response("## Page 1\n\nOnly the first page made it.")
            return make_gemini_response("per-page text")

        processor.client.models.generate_content.side_effect = gen
        result = processor.process_pdf(sample_pdf, show_progress=False)  # auto
        assert result.success
        assert result.mode == "per_page"
        assert result.fell_back_from_whole_pdf is True
        assert result.page_count == 2  # per-page recovered both pages
        assert processor.client.models.generate_content.call_count == 3

    def test_no_fallback_when_complete(self, processor, sample_pdf):
        # A complete whole-PDF response (all pages, STOP, terminal sentinel) ->
        # no fallback, 1 call.
        from tests.conftest import make_gemini_response

        processor.client.models.generate_content.return_value = make_gemini_response(
            "## Page 1\n\nA\n\n## Page 2\n\nB\n\n<!-- OCR-END -->"
        )
        result = processor.process_pdf(sample_pdf, show_progress=False)  # auto
        assert result.mode == "whole_pdf"
        assert result.fell_back_from_whole_pdf is False
        assert processor.client.models.generate_content.call_count == 1

    def test_whole_pdf_mode_does_not_fall_back(self, processor, sample_pdf):
        # Forced whole_pdf: even a truncated response is kept (no fallback).
        from tests.conftest import make_gemini_response

        resp = make_gemini_response("## Page 1\n\nonly one page")
        resp.candidates[0].finish_reason = "MAX_TOKENS"
        processor.client.models.generate_content.return_value = resp
        result = processor.process_pdf(sample_pdf, show_progress=False, mode="whole_pdf")
        assert result.mode == "whole_pdf"
        assert result.fell_back_from_whole_pdf is False
        assert processor.client.models.generate_content.call_count == 1

    def test_fallback_on_missing_sentinel_stop_finish(self, processor, sample_pdf):
        # HIGH fix: a STOP-finish response that reaches the last page marker but
        # was cut mid-body (no terminal ``<!-- OCR-END -->`` sentinel) must be
        # treated as truncated -> auto-fallback. Without the sentinel oracle this
        # is the silent data-loss mode codex rated HIGH: max(recovered)==actual so
        # the page signal stays quiet and the cut tail is cached as completed.
        from tests.conftest import make_gemini_response

        first = {"done": False}

        def gen(*args, **kwargs):
            if not first["done"]:
                first["done"] = True
                # Markers for BOTH pages (max recovered == actual_pages) and a
                # STOP finish, but NO terminal sentinel: the body of page 2 was
                # cut off. is_truncated alone returns False here.
                resp = make_gemini_response(
                    "## Page 1\n\nFull first page.\n\n## Page 2\n\nSecond page cut mid-sen"
                )
                resp.candidates[0].finish_reason = "STOP"
                return resp
            return make_gemini_response("per-page text")

        processor.client.models.generate_content.side_effect = gen
        result = processor.process_pdf(sample_pdf, show_progress=False)  # auto
        assert result.success
        assert result.mode == "per_page"
        assert result.fell_back_from_whole_pdf is True
        # 1 whole-PDF call + 2 per-page calls = 3.
        assert processor.client.models.generate_content.call_count == 3

    def test_fallback_on_markerless_multipage(self, processor, sample_pdf):
        # HIGH fix: a multi-page PDF (actual_pages > 1) whose native response
        # carries ZERO ``## Page N`` markers collapses to a single blob. The
        # recovered set is empty so the contract's page signal is disabled and
        # is_truncated returns False -> previously cached as ONE page (markerless
        # collapse). It must now be treated as truncation -> auto-fallback.
        from tests.conftest import make_gemini_response

        first = {"done": False}

        def gen(*args, **kwargs):
            if not first["done"]:
                first["done"] = True
                # No page markers at all, STOP finish, even WITH a sentinel: the
                # markerless-multipage signal alone must still force fallback.
                resp = make_gemini_response(
                    "One undivided blob for a 2-page PDF.\n\n<!-- OCR-END -->"
                )
                resp.candidates[0].finish_reason = "STOP"
                return resp
            return make_gemini_response("per-page text")

        processor.client.models.generate_content.side_effect = gen
        result = processor.process_pdf(sample_pdf, show_progress=False)  # auto
        assert result.success
        assert result.mode == "per_page"
        assert result.fell_back_from_whole_pdf is True
        assert result.page_count == 2  # per-page recovered both pages
        assert processor.client.models.generate_content.call_count == 3

    def test_complete_with_sentinel_no_fallback_and_stripped(self, processor, tmp_path, sample_pdf):
        # HIGH fix (happy path): a complete response (one marker per page + a
        # terminal sentinel, STOP) must NOT fall back, AND the sentinel must be
        # stripped from the saved markdown body (it never leaks to disk).
        from tests.conftest import make_gemini_response

        processor.client.models.generate_content.return_value = make_gemini_response(
            "## Page 1\n\nFirst.\n\n## Page 2\n\nSecond.\n\n<!-- OCR-END -->"
        )
        result = processor.process_pdf(sample_pdf, show_progress=False)  # auto
        assert result.success
        assert result.mode == "whole_pdf"
        assert result.fell_back_from_whole_pdf is False
        assert processor.client.models.generate_content.call_count == 1
        # Sentinel stripped from the in-memory page bodies...
        assert all("OCR-END" not in p for p in result.pages)
        # ...and from the persisted markdown on disk.
        md_path = processor.save_results(result, tmp_path, "sample.pdf")
        assert "OCR-END" not in md_path.read_text(encoding="utf-8")


# NOTE: The truncation-signal logic (``is_truncated``) and the native-response
# page splitter (``split_native_pages``) now live in the shared
# ``ocr-output-contract`` package and are unit-tested there. gemini only tests how
# those helpers behave WHEN DRIVEN by its processor (native/auto-fallback tests
# below), not the helpers in isolation.


class TestOCRProcessorPerPage:
    """Tests for per-page PDF processing (opt-in via --per-page)."""

    @pytest.fixture
    def processor(self, mock_config, mock_genai_client):
        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_genai.Client.return_value = mock_genai_client
            processor = OCRProcessor(mock_config)
            processor.client = mock_genai_client
            return processor

    def test_pdf_produces_one_result_per_page(self, processor, sample_pdf):
        # sample_pdf fixture has 2 pages -> 2 Gemini calls, 2 page entries.
        result = processor.process_pdf(sample_pdf, show_progress=False, per_page=True)
        assert result.success
        assert result.page_count == 2
        assert processor.client.models.generate_content.call_count == 2

    def test_pdf_page_failure_is_tracked(self, processor, sample_pdf):
        from tests.conftest import make_gemini_response

        calls = {"n": 0}

        def gen(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ValueError("page 1 boom")
            return make_gemini_response("ok")

        processor.client.models.generate_content.side_effect = gen
        result = processor.process_pdf(sample_pdf, show_progress=False, per_page=True)
        assert not result.success
        assert 1 in result.page_errors
        assert result.page_count == 1
        assert result.recovered_page_numbers == [2]
        assert "*[OCR failed" not in result.text
        assert result.status.value == "partial"

    def test_pdf_two_of_three_pages_fail_is_still_partial(self, processor, tmp_path):
        import fitz

        pdf = tmp_path / "three.pdf"
        doc = fitz.open()
        for i in range(3):
            p = doc.new_page()
            p.insert_text((72, 72), f"Page {i + 1}")
        doc.save(pdf)
        doc.close()

        from tests.conftest import make_gemini_response

        calls = {"n": 0}

        def gen(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] in (1, 3):
                raise ValueError(f"page {calls['n']} boom")
            return make_gemini_response("page 2 ok")

        processor.client.models.generate_content.side_effect = gen
        result = processor.process_pdf(pdf, show_progress=False, per_page=True)
        assert result.status.value == "partial"
        assert result.page_count == 1
        assert result.recovered_page_numbers == [2]


class TestOCRProcessorSaveResults:
    """Tests for saving OCR results."""

    @pytest.fixture
    def processor(self, mock_config, mock_genai_client):
        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_genai.Client.return_value = mock_genai_client
            processor = OCRProcessor(mock_config)
            processor.client = mock_genai_client
            return processor

    def test_save_results_creates_per_document_folder(self, processor, tmp_path, sample_image):
        result = OCRResult(
            file_path=sample_image, pages=["Test content"], success=True, processing_time=1.5
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        output_path = processor.save_results(result, output_dir, "sample.png")

        # Per-document folder mirroring the relative key. v0.1.1 disambiguates
        # non-PDF inputs as <stem>_<ext> so a/foo.pdf and a/foo.png never collide;
        # the .md keeps the clean stem name.
        assert output_path.parent.name == "sample_png"
        assert output_path.name == "sample.md"
        assert output_path.exists()

    def test_save_results_clean_markdown_with_page_header(self, processor, tmp_path, sample_image):
        result = OCRResult(
            file_path=sample_image, pages=["Test content"], success=True, processing_time=1.5
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        output_path = processor.save_results(result, output_dir, "sample.png")
        content = output_path.read_text()

        # Clean markdown — page header, no YAML frontmatter
        assert "## Page 1" in content
        assert "Test content" in content
        assert not content.lstrip().startswith("---")
        assert "OCR Results" not in content

    def test_save_results_handles_failure_without_placeholder(
        self, processor, tmp_path, sample_image
    ):
        output_dir = tmp_path / "output"
        stale_dir = output_dir / "sample_png"
        stale_dir.mkdir(parents=True)
        stale_md = stale_dir / "sample.md"
        stale_md.write_text("stale content", encoding="utf-8")

        result = OCRResult(
            file_path=sample_image,
            pages=[],
            success=False,
            error="API timeout",
            processing_time=1.0,
        )
        output_path = processor.save_results(result, output_dir, "sample.png")
        assert output_path is None
        assert not stale_md.exists()

    def test_save_results_with_extracted_images(self, processor, tmp_path, sample_pdf):
        # A 1x1 PNG so PIL can open/re-encode it.
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (1, 1), "white").save(buf, format="PNG")
        png_bytes = buf.getvalue()

        result = OCRResult(
            file_path=sample_pdf,
            pages=["Content"],
            success=True,
            processing_time=1.0,
            extracted_images=[
                {"page": 1, "index": 1, "data": png_bytes, "ext": "png", "width": 1, "height": 1}
            ],
        )
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        md_path = processor.save_results(result, output_dir, "sample.pdf")

        figures_dir = output_dir / "sample" / "figures"
        assert figures_dir.exists()
        # Canonical figure naming + resolving link.
        assert (figures_dir / "figure_1_page1.png").exists()
        assert "figures/figure_1_page1.png" in md_path.read_text()


class TestOCRProcessorErrorHandling:
    """Tests for error handling in processor."""

    @pytest.fixture
    def processor(self, mock_config, mock_genai_client):
        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_genai.Client.return_value = mock_genai_client
            processor = OCRProcessor(mock_config)
            processor.client = mock_genai_client
            return processor

    def test_api_error_handling(self, processor, sample_image):
        processor.client.models.generate_content.side_effect = ValueError("API Error")
        result = processor.process_image(sample_image)
        assert result.success is False
        assert result.error is not None

    def test_file_size_validation_pdf_returns_failed_not_raises(
        self, processor, mock_config, tmp_path
    ):
        # An oversized PDF must NOT raise out of process_file (which would abort a
        # batch); it returns a FAILED OCRResult so the failure is recorded as
        # status=failed and the batch continues (canon SYS-02). Validation now
        # lives INSIDE the try in both PDF paths.
        mock_config.max_file_size_mb = 0.0001
        large_file = tmp_path / "large.pdf"
        large_file.write_bytes(b"x" * 10000)

        result = processor.process_file(large_file)
        assert result.success is False
        assert result.status.value == "failed"
        assert "exceeds maximum" in (result.error or "")

    def test_file_size_validation_image_returns_failed(self, processor, mock_config, tmp_path):
        # Images already validated inside their try; assert the same FAILED result.
        mock_config.max_file_size_mb = 0.0001
        large_img = tmp_path / "large.png"
        from PIL import Image as _Image

        _Image.new("RGB", (200, 200), "white").save(large_img)

        result = processor.process_file(large_img)
        assert result.success is False
        assert result.status.value == "failed"
        assert "exceeds maximum" in (result.error or "")


@pytest.mark.parametrize(
    "model",
    [
        "gemini-3-flash-preview",
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "models/gemini-4-hydrogen",
    ],
)
def test_gemini_3_flash_and_4_thinking_level_is_low(mock_config, model):
    """Gemini 3.x Flash and 4.x models reject MINIMAL with HTTP 400 and default to HIGH on 4.x;
    explicit LOW cuts thinking-token overhead while staying accepted by all of them."""
    mock_config.model = model
    with patch("gemini_ocr.processor.genai"):
        processor = OCRProcessor(mock_config)
    thinking = processor._build_generation_config().thinking_config
    assert thinking is not None
    assert str(thinking.thinking_level).upper().endswith("LOW")


@pytest.mark.parametrize("model", ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-3-pro"])
def test_non_matching_models_omit_low_thinking_config(mock_config, model):
    """Gemini 2.x and Gemini 3 Pro must not receive the 3.x-Flash/4.x LOW thinking config."""
    mock_config.model = model
    with patch("gemini_ocr.processor.genai"):
        processor = OCRProcessor(mock_config)
    assert processor._build_generation_config().thinking_config is None


def test_printed_numbers_rule_in_every_prompt():
    """socr#1343: every prompt, per-page and native, carries the printed-numbers rule."""
    from gemini_ocr.processor import _PRINTED_NUMBERS_RULE, OCR_PROMPTS, OCR_PROMPTS_NATIVE

    assert "only numbers that are printed" in _PRINTED_NUMBERS_RULE
    assert OCR_PROMPTS and set(OCR_PROMPTS) == set(OCR_PROMPTS_NATIVE)
    for task, prompt in OCR_PROMPTS.items():
        assert _PRINTED_NUMBERS_RULE in prompt, task
        assert _PRINTED_NUMBERS_RULE in OCR_PROMPTS_NATIVE[task], task


class TestSDKErrorFormattingAndRetry:
    """Modern google-genai error handling, FinishReason reporting, redaction, token logging."""

    def test_api_error_retryable_classification(self):
        from google.genai import errors as genai_errors

        err_429 = genai_errors.ClientError(
            429,
            {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
        )
        err_503 = genai_errors.ServerError(
            503, {"error": {"code": 503, "message": "Model overloaded", "status": "UNAVAILABLE"}}
        )
        err_400 = genai_errors.ClientError(
            400, {"error": {"code": 400, "message": "Bad request", "status": "INVALID_ARGUMENT"}}
        )
        err_cap = genai_errors.ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Monthly spending cap exceeded",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )
        assert OCRProcessor._is_retryable(err_429) is True
        assert OCRProcessor._is_retryable(err_503) is True
        assert OCRProcessor._is_retryable(err_400) is False
        assert OCRProcessor._is_retryable(err_cap) is False

    def test_finish_reason_recitation_and_safety_reporting(
        self, mock_config, mock_genai_client, sample_image, caplog
    ):
        import logging

        from google.genai import types

        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_genai.Client.return_value = mock_genai_client
            proc = OCRProcessor(mock_config)
            proc.client = mock_genai_client

        cand = MagicMock()
        cand.finish_reason = types.FinishReason.RECITATION
        cand.content = MagicMock(parts=[])
        cand.safety_ratings = None
        resp = MagicMock()
        resp.candidates = [cand]
        resp.usage_metadata = None
        proc.client.models.generate_content.return_value = resp

        with caplog.at_level(logging.ERROR, logger="gemini_ocr.processor"):
            result = proc.process_image(sample_image)

        assert not result.success
        assert "FinishReason.RECITATION" in (result.error or "")
        assert "recitation" in (result.error or "").lower()
        assert any("FinishReason.RECITATION" in rec.message for rec in caplog.records)

        # SAFETY with partial text still fails as blocked
        part = MagicMock()
        part.text = "partial censored"
        part.thought = False
        cand.finish_reason = types.FinishReason.SAFETY
        cand.content = MagicMock(parts=[part])
        result_safety = proc.process_image(sample_image)
        assert not result_safety.success
        assert "FinishReason.SAFETY" in (result_safety.error or "")
        assert "blocked" in (result_safety.error or "").lower()

        # Empty candidates with prompt_feedback.block_reason
        resp_blocked = MagicMock()
        resp_blocked.candidates = []
        resp_blocked.prompt_feedback = MagicMock(block_reason=types.BlockedReason.SAFETY)
        proc.client.models.generate_content.return_value = resp_blocked
        result_fb = proc.process_image(sample_image)
        assert not result_fb.success
        assert "SAFETY" in (result_fb.error or "")
        assert "blocked" in (result_fb.error or "").lower()

    def test_token_usage_logging_and_mock_guard(
        self, mock_config, mock_genai_client, sample_image, caplog
    ):
        import logging

        from tests.conftest import make_gemini_response

        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_genai.Client.return_value = mock_genai_client
            proc = OCRProcessor(mock_config)
            proc.client = mock_genai_client

        # Unconfigured MagicMock usage_metadata must NOT log bogus counts
        unconfigured = make_gemini_response("ok")
        unconfigured.usage_metadata = MagicMock()
        proc.client.models.generate_content.return_value = unconfigured
        with caplog.at_level(logging.INFO, logger="gemini_ocr.processor"):
            r0 = proc.process_image(sample_image)
        assert r0.input_tokens is None
        assert not any("Token usage" in rec.message for rec in caplog.records)

        # Real int counts are logged in socr-parseable format and stored on OCRResult
        usage = MagicMock()
        usage.prompt_token_count = 150
        usage.candidates_token_count = 42
        usage.thoughts_token_count = 10
        usage.cached_content_token_count = 0
        usage.total_token_count = 202
        proc.client.models.generate_content.return_value = make_gemini_response(
            "ok", usage_metadata=usage
        )
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="gemini_ocr.processor"):
            r1 = proc.process_image(sample_image)
        assert r1.input_tokens == 150
        assert r1.output_tokens == 42
        assert any("input_tokens=150 output_tokens=42" in rec.message for rec in caplog.records)

    def test_api_key_never_leaks_in_errors_or_metadata(
        self, mock_config, mock_genai_client, sample_image, tmp_path, caplog
    ):
        import json
        import logging

        from google.genai import errors as genai_errors

        secret = "AIzaSySuperSecretKey1234567890ABCD"
        mock_config.api_key = secret
        with patch("gemini_ocr.processor.genai") as mock_genai:
            mock_genai.Client.return_value = mock_genai_client
            proc = OCRProcessor(mock_config)
            proc.client = mock_genai_client

        err = genai_errors.ClientError(
            403,
            {
                "error": {
                    "code": 403,
                    "message": (
                        f"API key not valid for https://generativelanguage.googleapis.com"
                        f"/v1beta/models?key={secret} x-goog-api-key: {secret}"
                    ),
                    "status": "PERMISSION_DENIED",
                }
            },
        )
        proc.client.models.generate_content.side_effect = err

        out = tmp_path / "out"
        with caplog.at_level(logging.ERROR, logger="gemini_ocr.processor"):
            outcome = proc.process(sample_image, output_path=out)

        assert outcome.exit_code != 0
        assert all(secret not in rec.message for rec in caplog.records)
        assert all(secret not in msg for msg in proc.last_errors)
        assert any("HTTP 403 PERMISSION_DENIED" in msg for msg in proc.last_errors)

        meta = json.loads((out / "sample_png" / "metadata.json").read_text())
        assert secret not in (meta.get("error") or "")
        assert "HTTP 403 PERMISSION_DENIED" in (meta.get("error") or "")
        assert "[REDACTED]" in (meta.get("error") or "")
