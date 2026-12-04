/**
 * How the departments (the access groups of data/manifest.yaml) look in the UI:
 * a readable name, a colour (CSS variables --dept-*, in index.css) and a few
 * example questions for the empty chat page.
 *
 * Only the look lives here. Which departments a user may search is decided
 * by the backend (/api/me: effective_groups); an unknown group still shows,
 * with its raw name and the neutral colour.
 */

const NAMES: Record<string, string> = {
  hr: "HR",
  procurement: "Procurement",
  "it-security": "IT security",
  public: "Public",
};

export function departmentName(group: string): string {
  return NAMES[group] ?? group;
}

export function departmentColor(group: string): string {
  return `var(--dept-${group}, var(--dept-public))`;
}

/** Order for lists: the user's own departments first, public last. */
export function sortDepartments(groups: string[]): string[] {
  return [...groups].sort((a, b) => Number(a === "public") - Number(b === "public") || a.localeCompare(b));
}

/** Example questions, in English and French (bge-m3 finds passages across the two languages). */
export const EXAMPLES: Record<string, string[]> = {
  hr: [
    "Dans quel délai dois-je déposer une plainte écrite pour harcèlement sexuel ?",
    "May staff members accept gifts from people outside the organisation?",
  ],
  procurement: [
    "What is the standstill period after a contract award decision?",
    "Quelles sont les méthodes de passation des marchés autorisées ?",
  ],
  "it-security": [
    "Faut-il payer la rançon après une attaque par rançongiciel ?",
    "How should administrator accounts be protected?",
  ],
  public: ["What counts as a collusive practice under the World Bank guidelines?"],
};
