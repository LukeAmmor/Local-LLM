/**
 * Tests of the formatters whose mistakes would be easy to miss on screen:
 * page labels (DOCX has none) and UTC times stored without a time zone.
 */
import { describe, expect, it } from "vitest";
import { initials, pageLabel, parseUtc } from "./format";

describe("pageLabel", () => {
  it("labels one page, a page range, and no page for DOCX", () => {
    expect(pageLabel({ page_start: 3, page_end: 3 })).toBe("p. 3");
    expect(pageLabel({ page_start: 3, page_end: 4 })).toBe("pp. 3–4");
    expect(pageLabel({ page_start: null, page_end: null })).toBeNull();
  });
});

describe("parseUtc", () => {
  it("reads a time without a zone as UTC", () => {
    expect(parseUtc("2026-11-26T13:32:00").toISOString()).toBe("2026-11-26T13:32:00.000Z");
    expect(parseUtc("2026-11-26T13:32:00+01:00").toISOString()).toBe("2026-11-26T12:32:00.000Z");
  });
});

describe("initials", () => {
  it("takes the first two words", () => {
    expect(initials("HR Manager")).toBe("HM");
    expect(initials("Administrator")).toBe("A");
  });
});
