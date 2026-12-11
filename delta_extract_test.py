#!/usr/bin/env python3
"""Local extraction test script for City of Delta development staff reports.

Routes table-heavy pages (matching development-spec keywords AND containing
PyMuPDF-detected tables) to local Ollama `qwen2.5vl:7b` for Markdown
transcription, extracts narrative pages directly via PyMuPDF, and passes the
combined Markdown to `qwen2.5:14b` with Pydantic structured output.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import Optional

import pymupdf
import requests
from pydantic import BaseModel, Field

OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"
DEFAULT_VL_MODEL = "qwen2.5vl:7b"
DEFAULT_LLM_MODEL = "qwen2.5:14b"

TABLE_ROUTING_KEYWORDS: tuple[str, ...] = (
    "project data",
    "zoning comparison",
    "floor space ratio",
    "parking",
    "unit mix",
)

VL_TRANSCRIPTION_PROMPT = (
    "Transcribe this City of Delta development staff report page into clean, "
    "accurate Markdown. Preserve all headings, paragraphs, footnotes, numbers, "
    "units, and exact wording verbatim. Convert all tables into well-formed "
    "GitHub-Flavored Markdown tables without omitting any rows, columns, or "
    "cell values. Output only the Markdown transcription with no commentary."
)

EXTRACTION_SYSTEM_PROMPT = (
    "You are an expert municipal planning analyst extracting structured data "
    "from City of Delta (British Columbia) development staff reports.\n"
    "Rules:\n"
    "1. Extract ONLY facts explicitly stated in the provided Markdown document.\n"
    "2. First write `plain_english_summary` (2-4 concise sentences understandable "
    "to a local resident) and `extraction_audit.verbatim_quotes` (exact verbatim "
    "quotes supporting key fields with the exact 1-based page number from the "
    "`--- PAGE X ---` marker).\n"
    "3. CRITICAL: You MUST populate every top-level field and every field inside "
    "`specs` using the facts you just found in `plain_english_summary` and "
    "`verbatim_quotes`. Never leave a field as null or empty if the value appears "
    "anywhere in the report or in your quotes.\n"
    "4. Only use null (for scalars) or [] (for lists) when the document genuinely "
    "does not mention that information. Never guess or fabricate values.\n\n"
    "Example of a properly populated output object (abbreviated):\n"
    "{\n"
    '  "plain_english_summary": "An application has been submitted to rezone 4850 Delta Street in Ladner to permit a 6-storey, 72-unit mixed-use residential building.",\n'
    '  "extraction_audit": {\n'
    '    "verbatim_quotes": [\n'
    '      {"field": "file_number", "page": 1, "quote": "File No. LU009456"},\n'
    '      {"field": "specs.total_units", "page": 2, "quote": "Total Dwelling Units: 72 (6 storeys)"}\n'
    "    ],\n"
    '    "missing_or_uncertain_fields": []\n'
    "  },\n"
    '  "file_number": "LU009456",\n'
    '  "project_title": "4850 Delta Street Mixed-Use Development",\n'
    '  "neighbourhood": "Ladner",\n'
    '  "addresses": ["4850 Delta Street"],\n'
    '  "specs": {\n'
    '    "storeys": "6 storeys",\n'
    '    "total_units": 72\n'
    "  }\n"
    "}"
)


class ZoningSpecs(BaseModel):
    existing_zoning: Optional[str] = Field(
        default=None, description="Current/existing zoning designation(s)."
    )
    proposed_zoning: Optional[str] = Field(
        default=None, description="Proposed zoning designation(s) or CD zone."
    )
    ocp_designation: Optional[str] = Field(
        default=None,
        description="Official Community Plan (OCP) land use designation, if stated.",
    )


class UnitMixEntry(BaseModel):
    unit_type: str = Field(
        description="Unit category (e.g., Studio, 1-Bedroom, 2-Bedroom, 3-Bedroom, Townhouse)."
    )
    count: Optional[int] = Field(
        default=None, description="Number of units of this type, if specified."
    )
    notes: Optional[str] = Field(
        default=None,
        description="Additional details such as percentage, tenure, or adaptable units.",
    )


class ParkingSpecs(BaseModel):
    provided_spaces: Optional[int] = Field(
        default=None, description="Total vehicle parking spaces proposed/provided."
    )
    required_spaces: Optional[int] = Field(
        default=None, description="Total vehicle parking spaces required by bylaw."
    )
    visitor_spaces: Optional[int] = Field(
        default=None, description="Visitor parking spaces, if separately stated."
    )
    bicycle_spaces: Optional[int] = Field(
        default=None, description="Total bicycle parking spaces, if stated."
    )
    notes: Optional[str] = Field(
        default=None,
        description="Variance details, EV readiness, loading bays, or parking notes.",
    )


class ProjectSpecs(BaseModel):
    zoning: Optional[ZoningSpecs] = Field(
        default=None, description="Existing and proposed zoning details."
    )
    storeys: Optional[str] = Field(
        default=None, description="Building height in storeys (e.g., '6 storeys')."
    )
    height: Optional[str] = Field(
        default=None, description="Building height measurement (e.g., '21.5 m')."
    )
    total_units: Optional[int] = Field(
        default=None, description="Total number of residential dwelling units."
    )
    unit_mix: list[UnitMixEntry] = Field(
        default_factory=list, description="Breakdown of dwelling units by type."
    )
    parking: Optional[ParkingSpecs] = Field(
        default=None, description="Vehicle and bicycle parking details."
    )
    fsr: Optional[str] = Field(
        default=None,
        description="Floor Space Ratio (FSR) proposed and/or permitted.",
    )
    cac: Optional[str] = Field(
        default=None,
        description="Community Amenity Contribution (CAC) amount or terms.",
    )


class TimelineEvent(BaseModel):
    date: Optional[str] = Field(
        default=None, description="Date of the milestone or council/committee meeting."
    )
    event: str = Field(
        description="Description of the milestone (e.g., Application Received, First/Second Reading, Public Hearing)."
    )
    status_or_outcome: Optional[str] = Field(
        default=None, description="Outcome or status of the event, if stated."
    )


class StaffContact(BaseModel):
    name: Optional[str] = Field(default=None, description="Staff contact full name.")
    title: Optional[str] = Field(default=None, description="Job title or role.")
    department: Optional[str] = Field(default=None, description="Department or division.")
    phone: Optional[str] = Field(default=None, description="Phone number.")
    email: Optional[str] = Field(default=None, description="Email address.")


class VerbatimQuote(BaseModel):
    field: str = Field(
        description="Dot-path of the extracted field this quote verifies (e.g., 'specs.total_units', 'file_number')."
    )
    page: int = Field(
        description="Exact 1-based page number from the `--- PAGE X ---` marker."
    )
    quote: str = Field(
        description="Exact verbatim text excerpt from that page supporting the extracted value."
    )


class ExtractionAudit(BaseModel):
    verbatim_quotes: list[VerbatimQuote] = Field(
        default_factory=list,
        description="Verbatim quotes with exact page numbers backing key extracted fields.",
    )
    missing_or_uncertain_fields: list[str] = Field(
        default_factory=list,
        description="Fields not found or ambiguous in the source document.",
    )


class FlatProjectSpecs(BaseModel):
    neighbourhood: str = Field(
        description="Delta neighbourhood/community (e.g., Ladner, Tsawwassen, North Delta), or empty string if not stated.",
    )
    current_zoning: str = Field(
        description="Existing/current zoning designation, or empty string if not stated.",
    )
    proposed_zoning: str = Field(
        description="Proposed zoning designation, or empty string if not stated.",
    )
    storeys: int | None = Field(
        description="Number of storeys as an integer (e.g., 6 for 'six-storey'), or null if not stated.",
    )
    total_units: int | None = Field(
        description="Total number of residential dwelling units as an integer, or null if not stated.",
    )
    one_bed_units: int | None = Field(
        description="Number of one-bedroom dwelling units as an integer, or null if not stated.",
    )
    two_bed_units: int | None = Field(
        description="Number of two-bedroom dwelling units as an integer, or null if not stated.",
    )
    three_bed_units: int | None = Field(
        description="Number of three-bedroom dwelling units as an integer, or null if not stated.",
    )
    commercial_units: int | None = Field(
        description="Number of commercial/retail units as an integer, or null if not stated.",
    )
    residential_parking: int | None = Field(
        description="Number of residential vehicle parking spaces as an integer, or null if not stated.",
    )
    commercial_parking: int | None = Field(
        description="Number of commercial vehicle parking spaces as an integer, or null if not stated.",
    )
    fsr: float | None = Field(
        description="Floor Space Ratio (FSR) as a float (e.g., 2.5), or null if not stated.",
    )
    cac_notes: str = Field(
        description="Short CAC (Community Amenity Contribution) amount or terms if explicitly mentioned; otherwise empty string \"\".",
    )


class DevelopmentProject(BaseModel):
    plain_english_summary: str = Field(
        description="Clear 2-4 sentence plain-English summary of what is being proposed and why it is before Council."
    )
    extraction_audit: ExtractionAudit = Field(
        default_factory=ExtractionAudit,
        description="Audit trail with verbatim quotes and exact page numbers.",
    )
    file_number: Optional[str] = Field(
        default=None, description="City of Delta file/application number (e.g., LU009456)."
    )
    project_title: Optional[str] = Field(
        default=None, description="Title or short name of the development project."
    )
    neighbourhood: Optional[str] = Field(
        default=None,
        description="Delta neighbourhood/community (e.g., Ladner, Tsawwassen, North Delta, Annacis Island).",
    )
    addresses: list[str] = Field(
        default_factory=list, description="Subject property street addresses."
    )
    applicant: Optional[str] = Field(
        default=None, description="Applicant or developer name."
    )
    application_types: list[str] = Field(
        default_factory=list,
        description="Application types (e.g., Rezoning, Development Permit, OCP Amendment, Subdivision).",
    )
    bylaw_numbers: list[str] = Field(
        default_factory=list,
        description="Referenced bylaw numbers (e.g., 'Bylaw No. 8345').",
    )
    current_status: Optional[str] = Field(
        default=None,
        description="Current stage or staff recommendation (e.g., 'Recommended for First and Second Reading').",
    )
    specs: ProjectSpecs = Field(
        default_factory=ProjectSpecs,
        description="Key quantitative and zoning specifications.",
    )
    timeline: list[TimelineEvent] = Field(
        default_factory=list,
        description="Chronological milestones, readings, public hearings, or next steps.",
    )
    staff_contact: Optional[StaffContact] = Field(
        default=None, description="City of Delta staff contact listed on the report."
    )


def find_matching_keywords(text: str) -> list[str]:
    """Return all routing keywords found in the page text (case-insensitive)."""
    lowered = text.lower()
    return [kw for kw in TABLE_ROUTING_KEYWORDS if kw in lowered]


def detect_table_count(page: pymupdf.Page) -> int:
    """Detect tables on a PDF page using PyMuPDF's built-in table finder."""
    try:
        finder = page.find_tables()
        return len(finder.tables) if finder and finder.tables else 0
    except Exception as exc:
        print(f"  [warn] Table detection failed on page {page.number + 1}: {exc}", file=sys.stderr)
        return 0


def call_ollama_generate(
    *,
    url: str,
    payload: dict,
    timeout: int = 600,
) -> str:
    """Invoke Ollama's /api/generate endpoint and return the response string."""
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
    except requests.HTTPError as exc:
        body = exc.response.text.strip() if exc.response is not None else ""
        detail = f" — {body}" if body else ""
        raise RuntimeError(f"Ollama API request to {url} failed: {exc}{detail}") from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Ollama API request to {url} failed: {exc}") from exc

    data = resp.json()
    if "response" not in data:
        raise RuntimeError(f"Unexpected Ollama response payload: {data}")
    if data.get("done_reason") == "length":
        print(
            f"  [warn] Ollama response for {payload.get('model')} hit context/token limit "
            f"(done_reason='length', prompt_tokens={data.get('prompt_eval_count')}, "
            f"output_tokens={data.get('eval_count')}). Consider increasing num_ctx.",
            file=sys.stderr,
        )
    return data["response"]


def transcribe_page_with_vl(
    page: pymupdf.Page,
    *,
    ollama_url: str,
    vl_model: str,
    dpi: int,
    vl_num_ctx: int,
    timeout: int,
) -> str:
    """Render a PDF page to PNG and transcribe it to Markdown using Ollama VL."""
    pix = page.get_pixmap(dpi=dpi)
    img_b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
    payload = {
        "model": vl_model,
        "prompt": VL_TRANSCRIPTION_PROMPT,
        "images": [img_b64],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": vl_num_ctx,
        },
    }
    return call_ollama_generate(url=ollama_url, payload=payload, timeout=timeout).strip()


def extract_pdf_to_markdown(
    pdf_path: Path,
    *,
    ollama_url: str,
    vl_model: str,
    dpi: int,
    vl_num_ctx: int,
    timeout: int,
) -> str:
    """Extract all pages of a PDF into combined Markdown with page markers."""
    page_blocks: list[str] = []

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        print(f"Processing '{pdf_path.name}' ({total_pages} pages)...")

        for idx, page in enumerate(doc):
            page_num = idx + 1
            raw_text = page.get_text("text").strip()
            matched_keywords = find_matching_keywords(raw_text)
            table_count = detect_table_count(page)

            use_vl = bool(matched_keywords) and table_count > 0
            if use_vl:
                print(
                    f"  Page {page_num:02d}/{total_pages:02d}: VL ({vl_model}) "
                    f"[tables={table_count}, keywords={matched_keywords}]"
                )
                t0 = time.perf_counter()
                content = transcribe_page_with_vl(
                    page,
                    ollama_url=ollama_url,
                    vl_model=vl_model,
                    dpi=dpi,
                    vl_num_ctx=vl_num_ctx,
                    timeout=timeout,
                )
                elapsed = time.perf_counter() - t0
                print(f"    -> transcribed in {elapsed:.1f}s ({len(content)} chars)")
            else:
                print(
                    f"  Page {page_num:02d}/{total_pages:02d}: PyMuPDF text "
                    f"[tables={table_count}, keywords={matched_keywords}]"
                )
                content = raw_text

            page_blocks.append(f"--- PAGE {page_num} ---\n{content}")

    return "\n\n".join(page_blocks)


def merge_flat_specs(
    project: DevelopmentProject, flat: FlatProjectSpecs
) -> DevelopmentProject:
    """Merge Pass 2 FlatProjectSpecs values into DevelopmentProject."""
    if flat.neighbourhood.strip():
        project.neighbourhood = flat.neighbourhood.strip()

    if flat.current_zoning.strip() or flat.proposed_zoning.strip():
        zoning = project.specs.zoning or ZoningSpecs()
        if flat.current_zoning.strip():
            zoning.existing_zoning = flat.current_zoning.strip()
        if flat.proposed_zoning.strip():
            zoning.proposed_zoning = flat.proposed_zoning.strip()
        project.specs.zoning = zoning

    if flat.storeys is not None:
        project.specs.storeys = f"{flat.storeys} storeys"

    if flat.total_units is not None:
        project.specs.total_units = flat.total_units

    flat_unit_mix: list[UnitMixEntry] = []
    if flat.one_bed_units is not None:
        flat_unit_mix.append(UnitMixEntry(unit_type="1-Bedroom", count=flat.one_bed_units))
    if flat.two_bed_units is not None:
        flat_unit_mix.append(UnitMixEntry(unit_type="2-Bedroom", count=flat.two_bed_units))
    if flat.three_bed_units is not None:
        flat_unit_mix.append(UnitMixEntry(unit_type="3-Bedroom", count=flat.three_bed_units))
    if flat.commercial_units is not None:
        flat_unit_mix.append(UnitMixEntry(unit_type="Commercial", count=flat.commercial_units))
    if flat_unit_mix:
        project.specs.unit_mix = flat_unit_mix

    if flat.residential_parking is not None or flat.commercial_parking is not None:
        parking = project.specs.parking or ParkingSpecs()
        total_provided = (flat.residential_parking or 0) + (flat.commercial_parking or 0)
        parking.provided_spaces = total_provided
        parts: list[str] = []
        if flat.residential_parking is not None:
            parts.append(f"{flat.residential_parking} residential")
        if flat.commercial_parking is not None:
            parts.append(f"{flat.commercial_parking} commercial")
        breakdown = ", ".join(parts)
        if parking.notes:
            if breakdown.lower() not in parking.notes.lower():
                parking.notes = f"{breakdown}; {parking.notes}"
        else:
            parking.notes = breakdown
        project.specs.parking = parking

    if flat.fsr is not None:
        project.specs.fsr = str(flat.fsr)

    if flat.cac_notes.strip():
        project.specs.cac = flat.cac_notes.strip()

    return project


def extract_structured_project(
    combined_markdown: str,
    *,
    ollama_url: str,
    llm_model: str,
    num_ctx: int,
    timeout: int,
) -> DevelopmentProject:
    """Run 2-pass structured extraction with Ollama and validate against DevelopmentProject."""
    print(f"Pass 1: Running structured extraction with {llm_model} ({len(combined_markdown)} chars)...")
    t0 = time.perf_counter()

    pass1_payload = {
        "model": llm_model,
        "system": EXTRACTION_SYSTEM_PROMPT,
        "prompt": (
            "Extract the City of Delta development project details from the "
            "following staff report Markdown and return valid JSON matching the schema.\n\n"
            f"{combined_markdown}"
        ),
        "format": DevelopmentProject.model_json_schema(),
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": num_ctx,
        },
    }

    raw_pass1 = call_ollama_generate(url=ollama_url, payload=pass1_payload, timeout=timeout)
    elapsed_p1 = time.perf_counter() - t0
    print(f"  -> Pass 1 finished in {elapsed_p1:.1f}s")

    project = DevelopmentProject.model_validate_json(raw_pass1)

    pass2_input = {
        "plain_english_summary": project.plain_english_summary,
        "verbatim_quotes": [
            q.model_dump(mode="json") for q in project.extraction_audit.verbatim_quotes
        ],
    }
    pass2_input_json = json.dumps(pass2_input, indent=2, ensure_ascii=False)

    print(f"Pass 2: Mapping flat specs from quotes with {llm_model} ({len(pass2_input_json)} chars)...")
    t1 = time.perf_counter()

    pass2_payload = {
        "model": llm_model,
        "system": (
            "You map extracted planning quotes into a compact flat JSON object. "
            "Keep every string value brief (at most 10 words). "
            "If a string field (such as cac_notes) is not explicitly mentioned in the quotes, "
            "return an empty string \"\" — never write explanations or commentary."
        ),
        "prompt": (
            "Map the exact facts from these quotes into the flat fields. "
            "Convert written numbers like 'six-storey' to integers (6) and 'four' to 4. "
            "Use null for missing numeric fields and \"\" for missing string fields.\n\n"
            f"{pass2_input_json}"
        ),
        "format": FlatProjectSpecs.model_json_schema(),
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": num_ctx,
            "num_predict": 512,
        },
    }

    raw_pass2 = call_ollama_generate(url=ollama_url, payload=pass2_payload, timeout=timeout)
    elapsed_p2 = time.perf_counter() - t1
    print(f"  -> Pass 2 finished in {elapsed_p2:.1f}s")

    flat_specs = FlatProjectSpecs.model_validate_json(raw_pass2)
    return merge_flat_specs(project, flat_specs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test local Ollama extraction of City of Delta development staff reports."
    )
    parser.add_argument(
        "pdf_path",
        type=Path,
        help="Path to the input City of Delta staff report PDF.",
    )
    parser.add_argument(
        "--ollama-url",
        default=OLLAMA_GENERATE_URL,
        help=f"Ollama /api/generate endpoint URL (default: {OLLAMA_GENERATE_URL}).",
    )
    parser.add_argument(
        "--vl-model",
        default=DEFAULT_VL_MODEL,
        help=f"Vision-language model for table-heavy pages (default: {DEFAULT_VL_MODEL}).",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_MODEL,
        help=f"Instruct model for structured JSON extraction (default: {DEFAULT_LLM_MODEL}).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="DPI used when rendering table-heavy pages for the VL model (default: 200).",
    )
    parser.add_argument(
        "--vl-num-ctx",
        type=int,
        default=16384,
        help="Context window size passed to Ollama for VL page transcription (default: 16384).",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=32768,
        help="Context window size passed to Ollama for structured extraction (default: 32768).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="HTTP timeout in seconds per Ollama call (default: 600).",
    )
    parser.add_argument(
        "--save-markdown",
        action="store_true",
        help="Also save the combined intermediate Markdown as <stem>_combined.md next to the PDF.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pdf_path: Path = args.pdf_path.expanduser().resolve()

    if not pdf_path.is_file():
        print(f"Error: PDF file not found: {pdf_path}", file=sys.stderr)
        return 1

    combined_md = extract_pdf_to_markdown(
        pdf_path,
        ollama_url=args.ollama_url,
        vl_model=args.vl_model,
        dpi=args.dpi,
        vl_num_ctx=args.vl_num_ctx,
        timeout=args.timeout,
    )

    if args.save_markdown:
        md_path = pdf_path.with_name(f"{pdf_path.stem}_combined.md")
        md_path.write_text(combined_md, encoding="utf-8")
        print(f"Saved combined Markdown to: {md_path}")

    project = extract_structured_project(
        combined_md,
        ollama_url=args.ollama_url,
        llm_model=args.llm_model,
        num_ctx=args.num_ctx,
        timeout=args.timeout,
    )

    output_path = pdf_path.with_name(f"{pdf_path.stem}_extracted.json")
    output_path.write_text(
        json.dumps(project.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved validated JSON output to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
