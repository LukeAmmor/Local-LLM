/**
 * Tests of the answer parser: citation forms, bold text, lists, and text
 * that looks like HTML (it must stay plain text).
 */
import { describe, expect, it } from "vitest";
import { parseAnswer, parseInline } from "./answer";

describe("parseInline", () => {
  it("finds the three citation forms", () => {
    expect(parseInline("Six mois [2].")).toEqual([
      { kind: "text", text: "Six mois ", bold: false },
      { kind: "cite", numbers: [2] },
      { kind: "text", text: ".", bold: false },
    ]);
    expect(parseInline("a [1][3]")).toEqual([
      { kind: "text", text: "a ", bold: false },
      { kind: "cite", numbers: [1] },
      { kind: "cite", numbers: [3] },
    ]);
    expect(parseInline("[1, 3]")).toEqual([{ kind: "cite", numbers: [1, 3] }]);
  });

  it("keeps brackets that are not citations as text", () => {
    expect(parseInline("see [Annex A]")).toEqual([{ kind: "text", text: "see [Annex A]", bold: false }]);
  });

  it("reads bold text, with a citation inside", () => {
    expect(parseInline("**six months [1]** at most")).toEqual([
      { kind: "text", text: "six months ", bold: true },
      { kind: "cite", numbers: [1] },
      { kind: "text", text: " at most", bold: false },
    ]);
  });

  it("leaves HTML as plain text", () => {
    expect(parseInline("<img src=x onerror=alert(1)>")).toEqual([
      { kind: "text", text: "<img src=x onerror=alert(1)>", bold: false },
    ]);
  });
});

describe("parseAnswer", () => {
  it("splits paragraphs at empty lines and joins wrapped lines", () => {
    const blocks = parseAnswer("First line\nsame paragraph.\n\nSecond paragraph.");
    expect(blocks.map((b) => b.kind)).toEqual(["paragraph", "paragraph"]);
    expect(blocks[0]).toEqual({ kind: "paragraph", inlines: [{ kind: "text", text: "First line same paragraph.", bold: false }] });
  });

  it("reads bullet and numbered lists, and the text before them", () => {
    const blocks = parseAnswer("Steps:\n1. Write [1]\n2. Send\n- note");
    expect(blocks.map((b) => (b.kind === "list" ? `${b.ordered ? "ol" : "ul"}:${b.items.length}` : b.kind))).toEqual([
      "paragraph",
      "ol:2",
      "ul:1",
    ]);
  });

  it("gives no block for an empty text (the start of a stream)", () => {
    expect(parseAnswer("")).toEqual([]);
  });
});
