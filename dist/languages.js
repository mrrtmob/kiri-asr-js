export const DEFAULT_LANGUAGE = "km";
/** Name of each language, and the folder names it is looked for under, the usual one first. */
export const LANGUAGES = {
    km: { name: "Khmer", folders: ["km", "kh", "khmer"] },
    en: { name: "English", folders: ["en", "english"] },
    zh: { name: "Chinese", folders: ["zh", "cn", "chinese"] },
    vi: { name: "Vietnamese", folders: ["vn", "vi", "vietnamese"] },
};
export const LANGUAGE_CODES = Object.keys(LANGUAGES);
/** "vn", "Vietnamese" or "vi" -> "vi". Throws for a language that is not known. */
export function languageCode(name) {
    const n = String(name).trim().toLowerCase();
    const code = LANGUAGE_CODES.find((c) => LANGUAGES[c].folders.includes(n));
    if (!code) {
        throw new Error(`Unknown language ${JSON.stringify(name)}; choose one of ` +
            LANGUAGE_CODES.map((c) => `${c} (${LANGUAGES[c].name})`).join(", "));
    }
    return code;
}
//# sourceMappingURL=languages.js.map