/**
 * Tests of the formatters whose mistakes would be easy to miss on screen:
 * page labels (DOCX has none), UTC times stored without a time zone, the
 * chat memory meter and the "Searched as" line.
 */
import { describe, expect, it } from "vitest";
import { initials, memoryLabel, memoryPercent, pageLabel, parseUtc, rewriteChanged } from "./format";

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

describe("memoryPercent", () => {
  it("rounds, and stops at 100 for a chat past its limit", () => {
    expect(memoryPercent({ used: 760, limit: 2000 })).toBe(38);
    expect(memoryPercent({ used: 2150, limit: 2000 })).toBe(100);
    expect(memoryPercent({ used: 0, limit: 0 })).toBe(0); // limit not known yet
  });

  it("labels the estimate", () => {
    expect(memoryLabel({ used: 760, limit: 2000 })).toBe("about 760 of 2,000 tokens");
  });
});

describe("rewriteChanged", () => {
  it("ignores case, spaces and the final punctuation", () => {
    expect(rewriteChanged("What is the deadline?", "what is  the deadline")).toBe(false);
    expect(rewriteChanged("Et à qui ?", "À qui adresser la plainte pour harcèlement ?")).toBe(true);
    expect(rewriteChanged("First question", null)).toBe(false);
  });
});
