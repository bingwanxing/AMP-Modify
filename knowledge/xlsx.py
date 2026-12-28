"""Dependency-free streaming reader for the inline-string XLSX V6 exports."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any, Iterator
from xml.etree import ElementTree


MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
NS = {"m": MAIN_NS, "r": REL_NS, "p": PACKAGE_REL_NS}
CELL_RE = re.compile(r"([A-Z]+)([0-9]+)$")


def _column_number(reference: str) -> int:
    match = CELL_RE.fullmatch(reference)
    if match is None:
        raise ValueError(f"invalid XLSX cell reference: {reference!r}")
    value = 0
    for character in match.group(1):
        value = value * 26 + ord(character) - ord("A") + 1
    return value


def _sheet_paths(archive: zipfile.ZipFile) -> dict[str, str]:
    workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
    relationships = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    targets = {
        relationship.attrib["Id"]: relationship.attrib["Target"].lstrip("/")
        for relationship in relationships.findall(f"{{{PACKAGE_REL_NS}}}Relationship")
    }
    paths: dict[str, str] = {}
    for sheet in workbook.findall("m:sheets/m:sheet", NS):
        relationship_id = sheet.attrib[f"{{{REL_NS}}}id"]
        target = targets[relationship_id]
        paths[sheet.attrib["name"]] = target if target.startswith("xl/") else f"xl/{target}"
    return paths


def _cell_value(cell: ElementTree.Element, shared_strings: list[str]) -> Any:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        parts = [item.text or "" for item in cell.findall("m:is//m:t", NS)]
        return "".join(parts)
    value = cell.find("m:v", NS)
    if value is None or value.text is None:
        return None
    if cell_type == "s":
        return shared_strings[int(value.text)]
    if cell_type == "b":
        return value.text == "1"
    return value.text


def iter_sheet_rows(path: Path, sheet_name: str) -> Iterator[dict[str, Any]]:
    """Yield a worksheet as dictionaries without loading the full XML into memory."""

    with zipfile.ZipFile(path) as archive:
        paths = _sheet_paths(archive)
        if sheet_name not in paths:
            return
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared_strings = [
                "".join(item.text or "" for item in value.findall(".//m:t", NS))
                for value in root.findall("m:si", NS)
            ]
        headers: list[str] | None = None
        with archive.open(paths[sheet_name]) as worksheet:
            for _, element in ElementTree.iterparse(worksheet, events=("end",)):
                if element.tag != f"{{{MAIN_NS}}}row":
                    continue
                values: list[Any] = []
                for cell in element.findall("m:c", NS):
                    column = _column_number(cell.attrib["r"])
                    while len(values) < column - 1:
                        values.append(None)
                    values.append(_cell_value(cell, shared_strings))
                element.clear()
                if headers is None:
                    headers = [str(value) for value in values]
                    continue
                values.extend([None] * (len(headers) - len(values)))
                yield dict(zip(headers, values[: len(headers)]))


def sheet_names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        return list(_sheet_paths(archive))
