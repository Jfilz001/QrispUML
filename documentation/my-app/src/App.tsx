import React, { useEffect, useMemo, useRef, useState } from "react";
import { dia, shapes } from "@joint/core";

export interface ParsedAttribute {
  visibility: string;
  name: string;
  type: string;
  raw: string;
}

export interface ParsedMethod {
  visibility: string;
  signature: string;
  returnType?: string;
  raw: string;
}

export interface ParsedClassNode {
  id: string;
  kind: "class" | "external";
  name: string;
  x: number;
  y: number;
  width: number;
  height: number;
  attributes: ParsedAttribute[];
  methods: ParsedMethod[];
  category?: string;
}

export type RelationKind = "inheritance" | "aggregation" | "association";

export interface ParsedRelationship {
  id: string;
  kind: RelationKind;
  sourceId?: string;
  targetId?: string;
  sourcePoint?: { x: number; y: number };
  targetPoint?: { x: number; y: number };
  waypoints: Array<{ x: number; y: number }>;
  sourceMultiplicity?: string;
  targetMultiplicity?: string;
}

function htmlToLines(rawValue: string): string[] {
  const doc = new DOMParser().parseFromString(rawValue, "text/html");
  doc.body.querySelectorAll("br").forEach((br) => br.replaceWith("\n"));
  doc.body.querySelectorAll("div, p").forEach((block, idx) => {
    if (idx > 0 && !block.textContent?.startsWith("\n")) {
      block.prepend("\n");
    }
  });
  return (doc.body.textContent ?? "")
    .split("\n")
    .map((line) => line.replace(/\u00a0/g, " ").trim())
    .filter(Boolean);
}

function parseStyle(styleStr: string): Record<string, string> {
  const map: Record<string, string> = {};
  for (const part of styleStr.split(";")) {
    if (!part.trim()) continue;
    const eqIdx = part.indexOf("=");
    if (eqIdx === -1) {
      map[part.trim()] = "true";
    } else {
      map[part.trim().slice(0, eqIdx)] = part.trim().slice(eqIdx + 1);
    }
  }
  return map;
}

function parseAttributeLine(line: string): ParsedAttribute {
  const visMatch = line.match(/^([+\-#~])\s*(.+)$/);
  const visibility = visMatch ? visMatch[1] : "+";
  const rest = visMatch ? visMatch[2] : line;

  const colonIdx = rest.indexOf(":");
  if (colonIdx === -1) {
    return { visibility, name: rest.trim(), type: "Any", raw: line };
  }
  return {
    visibility,
    name: rest.slice(0, colonIdx).trim(),
    type: rest.slice(colonIdx + 1).trim(),
    raw: line,
  };
}

function parseMethodLines(lines: string[]): ParsedMethod[] {
  const methods: ParsedMethod[] = [];
  let buffer = "";

  for (const line of lines) {
    buffer = buffer ? `${buffer} ${line}` : line;
    const openCount = (buffer.match(/\(/g) ?? []).length;
    const closeCount = (buffer.match(/\)/g) ?? []).length;
    if (openCount <= closeCount) {
      const visMatch = buffer.match(/^([+\-#~])\s*(.+)$/);
      const visibility = visMatch ? visMatch[1] : "+";
      const body = visMatch ? visMatch[2] : buffer;

      const retSplit = body.match(/^(.+\))\s*:\s*(.+)$/);
      methods.push({
        visibility,
        signature: retSplit ? retSplit[1].trim() : body.trim(),
        returnType: retSplit ? retSplit[2].trim() : undefined,
        raw: buffer,
      });
      buffer = "";
    }
  }

  return methods;
}

function classifyEdge(style: Record<string, string>): RelationKind {
  if (style.endArrow === "block" && style.endFill === "0") {
    return "inheritance";
  }
  if (style.endArrow === "diamondThin" && style.endFill === "0") {
    return "aggregation";
  }
  return "association";
}

export function parseDrawioXml(xmlString: string): {
  nodes: ParsedClassNode[];
  relationships: ParsedRelationship[];
} {
  const xmlDoc = new DOMParser().parseFromString(xmlString, "application/xml");
  const cells = Array.from(xmlDoc.querySelectorAll("mxCell"));

  const parentById = new Map<string, string>();
  const swimlaneIds = new Set<string>();
  const childrenByParent = new Map<string, Element[]>();

  for (const cell of cells) {
    const id = cell.getAttribute("id") ?? "";
    const parent = cell.getAttribute("parent") ?? "";
    const style = parseStyle(cell.getAttribute("style") ?? "");
    if (id) {
      parentById.set(id, parent);
      if ("swimlane" in style) swimlaneIds.add(id);
    }
    const list = childrenByParent.get(parent) ?? [];
    list.push(cell);
    childrenByParent.set(parent, list);
  }

  const resolveClassOrNodeId = (rawId: string | null): string | undefined => {
    if (!rawId) return undefined;
    let curr: string | undefined = rawId;
    while (curr) {
      if (swimlaneIds.has(curr)) return curr;
      const p = parentById.get(curr);
      if (!p || p === "1" || p === "0") break;
      curr = p;
    }
    return rawId;
  };

  const nodes: ParsedClassNode[] = [];
  const multiplicityLabels: Array<{ text: string; x: number; y: number }> = [];

  for (const cell of cells) {
    if (cell.getAttribute("vertex") !== "1") continue;
    const id = cell.getAttribute("id") ?? "";
    const style = parseStyle(cell.getAttribute("style") ?? "");
    const value = cell.getAttribute("value") ?? "";
    const geom = cell.querySelector("mxGeometry");

    const x = Number(geom?.getAttribute("x") ?? 0);
    const y = Number(geom?.getAttribute("y") ?? 0);
    const width = Number(geom?.getAttribute("width") ?? 160);
    const height = Number(geom?.getAttribute("height") ?? 100);

    if ("swimlane" in style) {
      const children = (childrenByParent.get(id) ?? []).filter(
        (c) => c.getAttribute("vertex") === "1",
      );
      children.sort(
        (a, b) =>
          Number(a.querySelector("mxGeometry")?.getAttribute("y") ?? 0) -
          Number(b.querySelector("mxGeometry")?.getAttribute("y") ?? 0),
      );

      const dividerY =
        children
          .filter(
            (c) => parseStyle(c.getAttribute("style") ?? "").line !== undefined,
          )
          .map((c) =>
            Number(c.querySelector("mxGeometry")?.getAttribute("y") ?? 0),
          )[0] ?? Infinity;

      const textCompartments = children.filter(
        (c) =>
          parseStyle(c.getAttribute("style") ?? "").text !== undefined &&
          parseStyle(c.getAttribute("style") ?? "").line === undefined,
      );

      const attrLines = textCompartments
        .filter(
          (c) =>
            Number(c.querySelector("mxGeometry")?.getAttribute("y") ?? 0) <
            dividerY,
        )
        .flatMap((c) => htmlToLines(c.getAttribute("value") ?? ""));

      const methodLines = textCompartments
        .filter(
          (c) =>
            Number(c.querySelector("mxGeometry")?.getAttribute("y") ?? 0) >
            dividerY,
        )
        .flatMap((c) => htmlToLines(c.getAttribute("value") ?? ""));

      nodes.push({
        id,
        kind: "class",
        name: htmlToLines(value)[0] ?? id,
        x,
        y,
        width,
        height,
        attributes: attrLines.map(parseAttributeLine),
        methods: parseMethodLines(methodLines),
      });
    } else if (
      parseStyle(cell.getAttribute("style") ?? "").text !== undefined &&
      !style.swimlane &&
      !/^[a-zA-Z0-9_]+$/.test(htmlToLines(value)[0] ?? "")
    ) {
      const txt = htmlToLines(value).join(" ").trim();
      if (/^(\*|\d+(\.\.(\d+|\*))?)$/.test(txt)) {
        multiplicityLabels.push({
          text: txt,
          x: x + width / 2,
          y: y + height / 2,
        });
      }
    } else if (cell.getAttribute("parent") === "1") {
      nodes.push({
        id,
        kind: "external",
        name: htmlToLines(value)[0] ?? id,
        x,
        y,
        width,
        height,
        attributes: [],
        methods: [],
      });
    }
  }

  const nodeById = new Map(nodes.map((n) => [n.id, n]));
  const relationships: ParsedRelationship[] = [];

  for (const cell of cells) {
    if (cell.getAttribute("edge") !== "1") continue;
    const id = cell.getAttribute("id") ?? "";
    const style = parseStyle(cell.getAttribute("style") ?? "");
    const geom = cell.querySelector("mxGeometry");

    const sourceId = resolveClassOrNodeId(cell.getAttribute("source"));
    const targetId = resolveClassOrNodeId(cell.getAttribute("target"));

    const sourcePointEl = geom?.querySelector('mxPoint[as="sourcePoint"]');
    const targetPointEl = geom?.querySelector('mxPoint[as="targetPoint"]');
    const waypoints = Array.from(
      geom?.querySelectorAll('Array[as="points"] > mxPoint') ?? [],
    ).map((pt) => ({
      x: Number(pt.getAttribute("x") ?? 0),
      y: Number(pt.getAttribute("y") ?? 0),
    }));

    const srcNode = sourceId ? nodeById.get(sourceId) : undefined;
    const tgtNode = targetId ? nodeById.get(targetId) : undefined;

    const srcAnchor = sourcePointEl
      ? {
          x: Number(sourcePointEl.getAttribute("x")),
          y: Number(sourcePointEl.getAttribute("y")),
        }
      : srcNode
        ? {
            x: srcNode.x + srcNode.width / 2,
            y: srcNode.y + srcNode.height / 2,
          }
        : undefined;

    const tgtAnchor = targetPointEl
      ? {
          x: Number(targetPointEl.getAttribute("x")),
          y: Number(targetPointEl.getAttribute("y")),
        }
      : tgtNode
        ? {
            x: tgtNode.x + tgtNode.width / 2,
            y: tgtNode.y + tgtNode.height / 2,
          }
        : undefined;

    let sourceMultiplicity: string | undefined;
    let targetMultiplicity: string | undefined;
    for (const lbl of multiplicityLabels) {
      const dSrc = srcAnchor
        ? Math.hypot(lbl.x - srcAnchor.x, lbl.y - srcAnchor.y)
        : Infinity;
      const dTgt = tgtAnchor
        ? Math.hypot(lbl.x - tgtAnchor.x, lbl.y - tgtAnchor.y)
        : Infinity;
      if (dSrc < 120 && dSrc <= dTgt) sourceMultiplicity = lbl.text;
      else if (dTgt < 120) targetMultiplicity = lbl.text;
    }

    relationships.push({
      id,
      kind: classifyEdge(style),
      sourceId,
      targetId,
      sourcePoint: sourcePointEl
        ? {
            x: Number(sourcePointEl.getAttribute("x")),
            y: Number(sourcePointEl.getAttribute("y")),
          }
        : undefined,
      targetPoint: targetPointEl
        ? {
            x: Number(targetPointEl.getAttribute("x")),
            y: Number(targetPointEl.getAttribute("y")),
          }
        : undefined,
      waypoints,
      sourceMultiplicity,
      targetMultiplicity,
    });
  }

  return { nodes, relationships };
}

export function populateJointGraph(
  graph: dia.Graph,
  parsed: { nodes: ParsedClassNode[]; relationships: ParsedRelationship[] },
): void {
  graph.clear();

  for (const node of parsed.nodes) {
    const rect = new shapes.standard.Rectangle({
      id: node.id,
      position: { x: node.x, y: node.y },
      size: { width: node.width, height: node.height },
      attrs: {
        body: {
          fill: node.kind === "external" ? "#f8fafc" : "#ffffff",
          stroke: "#334155",
          strokeDasharray: node.kind === "external" ? "4 2" : undefined,
        },
        label: {
          text: [
            node.name,
            ...node.attributes.map(
              (a) => `${a.visibility} ${a.name}: ${a.type}`,
            ),
            "────────────",
            ...node.methods.map(
              (m) =>
                `${m.visibility} ${m.signature}${m.returnType ? `: ${m.returnType}` : ""}`,
            ),
          ].join("\n"),
          fontSize: 11,
          textAnchor: "middle",
          textVerticalAnchor: "middle",
        },
      },
    });

    rect.set("umlData", node);
    graph.addCell(rect);
  }

  for (const rel of parsed.relationships) {
    const link = new shapes.standard.Link({
      id: rel.id,
      source: rel.sourceId
        ? { id: rel.sourceId }
        : rel.sourcePoint
          ? rel.sourcePoint
          : { x: 0, y: 0 },
      target: rel.targetId
        ? { id: rel.targetId }
        : rel.targetPoint
          ? rel.targetPoint
          : { x: 0, y: 0 },
      vertices: rel.waypoints,
      router: { name: "orthogonal" },
      attrs: {
        line: {
          stroke: "#334155",
          strokeWidth: 1.5,
          targetMarker:
            rel.kind === "inheritance"
              ? {
                  type: "path",
                  d: "M 12 -6 L 0 0 L 12 6 z",
                  fill: "#ffffff",
                  stroke: "#334155",
                }
              : rel.kind === "aggregation"
                ? {
                    type: "path",
                    d: "M 14 0 L 7 -5 L 0 0 L 7 5 z",
                    fill: "#ffffff",
                    stroke: "#334155",
                  }
                : { type: "classic" },
        },
      },
      labels: [
        ...(rel.sourceMultiplicity
          ? [
              {
                position: 0.15,
                attrs: { text: { text: rel.sourceMultiplicity, fontSize: 11 } },
              },
            ]
          : []),
        ...(rel.targetMultiplicity
          ? [
              {
                position: 0.85,
                attrs: { text: { text: rel.targetMultiplicity, fontSize: 11 } },
              },
            ]
          : []),
      ],
    });

    link.set("umlRelation", rel);
    graph.addCell(link);
  }
}

const SAMPLE_DRAWIO_XML = `<mxfile><diagram name="Seite-1" id="sample"><mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/></root></mxGraphModel></diagram></mxfile>`;

function App() {
  const paperContainerRef = useRef<HTMLDivElement | null>(null);
  const graphRef = useRef<dia.Graph | null>(null);
  const paperRef = useRef<dia.Paper | null>(null);

  const [xmlText, setXmlText] = useState<string>(SAMPLE_DRAWIO_XML);
  const [visibleRelations, setVisibleRelations] = useState<
    Record<RelationKind, boolean>
  >({
    inheritance: true,
    aggregation: true,
    association: true,
  });

  const parsed = useMemo(() => parseDrawioXml(xmlText), [xmlText]);

  useEffect(() => {
    if (!paperContainerRef.current) return;

    const graph = new dia.Graph({}, { cellNamespace: shapes });
    const paper = new dia.Paper({
      el: paperContainerRef.current,
      model: graph,
      width: "100%",
      height: 750,
      gridSize: 10,
      drawGrid: true,
      background: { color: "#f8fafc" },
      cellViewNamespace: shapes,
    });

    graphRef.current = graph;
    paperRef.current = paper;

    return () => {
      paper.remove();
    };
  }, []);

  useEffect(() => {
    if (!graphRef.current || !paperRef.current) return;

    const filteredRelationships = parsed.relationships.filter(
      (r) => visibleRelations[r.kind],
    );

    populateJointGraph(graphRef.current, {
      nodes: parsed.nodes,
      relationships: filteredRelationships,
    });

    if (parsed.nodes.length > 0) {
      paperRef.current.transformToFitContent({ padding: 40 });
    }
  }, [parsed, visibleRelations]);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setXmlText(reader.result);
      }
    };
    reader.readAsText(file);
  };

  return (
    <div style={{ padding: 16, fontFamily: "sans-serif" }}>
      <div
        style={{
          display: "flex",
          gap: 16,
          alignItems: "center",
          marginBottom: 12,
        }}
      >
        <input type="file" accept=".drawio,.xml" onChange={handleFileUpload} />
        {(["inheritance", "aggregation", "association"] as RelationKind[]).map(
          (kind) => (
            <label
              key={kind}
              style={{ display: "flex", gap: 4, alignItems: "center" }}
            >
              <input
                type="checkbox"
                checked={visibleRelations[kind]}
                onChange={(e) =>
                  setVisibleRelations((prev) => ({
                    ...prev,
                    [kind]: e.target.checked,
                  }))
                }
              />
              {kind}
            </label>
          ),
        )}
      </div>
      <div
        ref={paperContainerRef}
        style={{
          border: "1px solid #cbd5e1",
          borderRadius: 6,
          overflow: "hidden",
        }}
      />
    </div>
  );
}

export default App;
