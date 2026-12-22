"""Build the five Word documents, one per official question document.

    python scripts/run_questions.py     # runs the answers and saves their output
    python scripts/build_parts.py       # writes reports/parts/*.docx and the coverage table

For every question a document shows the official wording, the approach, the code, the
output and what the output means. The code is read from src/questions/ and the output
from artifacts/questions/, so both are exactly what was run.
"""
from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from questions import QUESTION_DIR, REGISTRY, source_of  # noqa: E402
from questions.interpretations import NOTES  # noqa: E402

OUT_DIR = ROOT / "reports" / "parts"
GITHUB = "https://github.com/miteshchvm/financial-forecasting-frontier"
NAVY, TEAL, SLATE = RGBColor(0x1B, 0x2A, 0x41), RGBColor(0x1B, 0x6E, 0x66), RGBColor(0x4B, 0x55, 0x63)

PARTS = {
    1: ("part1_hadoop_hive", "Part_1_Hadoop_and_Hive", "Data Analysis and Management using Hadoop & Hive",
        ["Environment: one Windows PC. No HDFS, YARN or HiveServer2 daemon was running.",
         "The MapReduce programs are Hadoop Streaming scripts in hadoop/mapreduce/. They were run locally as separate mapper, combiner and reducer "
         "processes. hadoop/05_run_mapreduce_cluster.sh submits the same files to a cluster and has not been run.",
         "The Hive queries are HiveQL, run through Spark's Hive catalog with an embedded Derby metastore."]),
    2: ("part2_spark_eda", "Part_2_Spark_EDA", "Exploratory Data Analysis (EDA) with Spark",
        ["Environment: PySpark 4.3.0 on one Windows PC with four task slots, local[4]."]),
    3: ("part3_spark_ml", "Part_3_Predictive_Modelling", "Predictive Modeling for Banking Trends",
        ["Environment: PySpark 4.3.0 with Spark MLlib, local[4], random seed 42.",
         "The model trained here has the settings of the delivered model in models/best_model and gives the same test scores."]),
    4: ("part4_streaming", "Part_4_Real_Time_Transactions", "Real-Time Transaction Analysis",
        ["Environment: Spark Structured Streaming 4.3.0, local[4]. New files in a folder play the role of a message queue such as Kafka.",
         "The stream is simulated from bank.csv, as the question document suggests. The event times are generated, because bank.csv has none.",
         "The project report describes a second streaming job, which raises alerts on simulated card payments (src/streaming.py)."]),
    5: ("part5_parallelism", "Part_5_Data_Parallelism", "Efficient Data Handling through Data Parallelism",
        ["Environment: PySpark 4.3.0, local[4]. Four task slots on one machine stand in for the executors of a cluster.",
         "Timings were taken on a PC that was also running other programs. The project report has a larger benchmark on 1.8 million rows."]),
}


def shade(paragraph, fill: str) -> None:
    """Give a paragraph a background colour."""
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    paragraph._p.get_or_add_pPr().append(shd)


def label(doc, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(6), Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold, run.font.size, run.font.color.rgb = True, Pt(9.5), TEAL


def mono_block(doc, text: str, fill: str) -> None:
    """Code or console output. Wide tables get a smaller font so that lines do not wrap."""
    lines = text.rstrip().splitlines()
    widest = max(len(line) for line in lines)
    size = min(8.0, max(4.5, 16.8 / (widest * 0.0194)))      # 17 cm text width; Consolas is 0.55 em wide
    p = doc.add_paragraph()
    p.paragraph_format.space_after, p.paragraph_format.line_spacing = Pt(4), 1.0
    shade(p, fill)
    for i, line in enumerate(lines):
        run = p.add_run(line)
        run.font.name, run.font.size = "Consolas", Pt(math.floor(size * 2) / 2)
        run._r.get_or_add_rPr().rFonts.set(qn("w:cs"), "Consolas")
        if i < len(lines) - 1:
            run.add_break(WD_BREAK.LINE)


def page_number(paragraph) -> None:
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        node = OxmlElement("w:fldChar" if kind else "w:instrText")
        if kind:
            node.set(qn("w:fldCharType"), kind)
        else:
            node.text = text
        run._r.append(node)


def new_document(title: str, part: int) -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.0)
    section.top_margin = section.bottom_margin = Cm(1.8)
    doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = "Calibri", Pt(10.5)
    for name, size, color in (("Title", 22, NAVY), ("Heading 1", 15, NAVY), ("Heading 2", 11.5, NAVY)):
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), color
        fonts = style._element.rPr.rFonts
        for attribute in [a for a in fonts.attrib if a.endswith("Theme")]:
            del fonts.attrib[attribute]
    doc.core_properties.author, doc.core_properties.title = "Mitesh Chavan", title
    footer = section.footer.paragraphs[0]
    footer.add_run(f"Module 7, Part {part}: {title}    Mitesh Chavan    Page ").font.size = Pt(8)
    page_number(footer)
    footer.runs[-1].font.size = Pt(8)
    return doc


def build_part(part: int) -> list[dict]:
    module, filename, title, facts = PARTS[part]
    importlib.import_module(f"questions.{module}")
    folder = QUESTION_DIR / f"part{part}"
    outputs = {q["id"]: q for q in json.loads((folder / "index.json").read_text(encoding="utf-8"))["questions"]}
    doc = new_document(title, part)
    doc.add_paragraph(title, style="Title")
    p = doc.add_paragraph()
    p.add_run("Module 7: Distributed Machine Learning. Part ").font.color.rgb = SLATE
    p.add_run(f"{part} of 5. Mitesh Chavan, December 2026.").font.color.rgb = SLATE
    doc.add_paragraph("Each question below has its official wording, my approach, the code, the output of that code, and what it means. The dataset is bank.csv "
                      "(4,521 clients, 17 columns) from the UCI Bank Marketing dataset.")
    for fact in facts:
        doc.add_paragraph(fact, style="List Bullet")
    doc.add_paragraph(f"Source file: src/questions/{module}.py. Saved output: artifacts/questions/part{part}/. Repository: {GITHUB}", style="List Bullet")

    section, rows = None, []
    for item in REGISTRY[part]:
        if item["section"] != section:
            section = item["section"]
            doc.add_heading(section, level=1)
        qid = item["id"]
        doc.add_heading(f"{qid}. {item['question']}", level=2)
        label(doc, "Approach")
        doc.add_paragraph(item["approach"])
        label(doc, "Code")
        code = source_of(item["func"])
        if part == 1 and "run_job(" in code:
            code = mapreduce_sources(code)
        mono_block(doc, code, "F4F6F8")
        text = (folder / outputs[qid]["output"]).read_text(encoding="utf-8").strip("\n").rstrip().expandtabs(20)
        if text:
            label(doc, "Output")
            mono_block(doc, text, "EEF6F4")
        for image in item["images"]:
            doc.add_picture(str(folder / image), width=Cm(14.5))
        label(doc, "What it means")
        doc.add_paragraph(NOTES[qid])
        rows.append({"id": qid, "question": item["question"], "document": f"reports/parts/{filename}.docx", "output": f"artifacts/questions/part{part}/{outputs[qid]['output']}"})

    doc.add_heading("How to run it again", level=1)
    mono_block(doc, f"python scripts/run_questions.py {part}\npython scripts/build_parts.py", "F4F6F8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DIR / f"{filename}.docx")
    print(f"Part {part}: {len(rows)} questions -> reports/parts/{filename}.docx")
    return rows


def mapreduce_sources(call: str) -> str:
    """The mapper and reducer files behind a job, followed by the call that ran them."""
    from run_local import JOBS

    name = next(job for job in JOBS if f'run_job("{job}"' in call)
    blocks = [f"# hadoop/mapreduce/{script}\n" + (ROOT / "hadoop" / "mapreduce" / script).read_text(encoding="utf-8").replace("#!/usr/bin/env python3\n", "").strip()
              for script in JOBS[name][:2]]
    return "\n\n\n".join(blocks + ["# src/questions/part1_hadoop_hive.py\n" + call])


def main() -> None:
    rows = [row for part in PARTS for row in build_part(part)]
    (QUESTION_DIR / "coverage.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} questions answered in five documents")


if __name__ == "__main__":
    main()
