/**
 * The languages a set of model folders can hold. A models folder has one folder per language,
 * each laid out like any Kiri ASR model: km/, en/, zh/, vn/.
 */
export type Language = "km" | "en" | "zh" | "vi";

export const DEFAULT_LANGUAGE: Language = "km";

/** Name of each language, and the folder names it is looked for under, the usual one first. */
export const LANGUAGES: Readonly<Record<Language, { name: string; folders: readonly string[] }>> = {
  km: { name: "Khmer", folders: ["km", "kh", "khmer"] },
  en: { name: "English", folders: ["en", "english"] },
  zh: { name: "Chinese", folders: ["zh", "cn", "chinese"] },
  vi: { name: "Vietnamese", folders: ["vn", "vi", "vietnamese"] },
};

export const LANGUAGE_CODES = Object.keys(LANGUAGES) as Language[];

/** "vn", "Vietnamese" or "vi" -> "vi". Throws for a language that is not known. */
export function languageCode(name: string): Language {
  const n = String(name).trim().toLowerCase();
  const code = LANGUAGE_CODES.find((c) => LANGUAGES[c].folders.includes(n));
  if (!code) {
    throw new Error(`Unknown language ${JSON.stringify(name)}; choose one of ` +
      LANGUAGE_CODES.map((c) => `${c} (${LANGUAGES[c].name})`).join(", "));
  }
  return code;
}
