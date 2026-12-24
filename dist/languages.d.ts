/**
 * The languages a set of model folders can hold. A models folder has one folder per language,
 * each laid out like any Kiri ASR model: km/, en/, zh/, vn/.
 */
export type Language = "km" | "en" | "zh" | "vi";
export declare const DEFAULT_LANGUAGE: Language;
/** Name of each language, and the folder names it is looked for under, the usual one first. */
export declare const LANGUAGES: Readonly<Record<Language, {
    name: string;
    folders: readonly string[];
}>>;
export declare const LANGUAGE_CODES: Language[];
/** "vn", "Vietnamese" or "vi" -> "vi". Throws for a language that is not known. */
export declare function languageCode(name: string): Language;
//# sourceMappingURL=languages.d.ts.map