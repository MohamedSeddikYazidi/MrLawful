async function request(path, options = {}) {
  const res = await fetch(`/api${path}`, options);
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    const d = data && data.detail;
    throw new Error(typeof d === "string" ? d : `Request failed (${res.status})`);
  }
  return data;
}
const post = (body) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  health: () => request("/health"),
  ask: (question, law_id) => request("/ask", post({ question, law_id: law_id || null })),
  search: (query, law_id, top_k) => request("/search", post({ query, law_id: law_id || null, top_k })),
  compare: (topic, top_k) => request("/compare", post({ topic, top_k })),
  article: (law, num) => request(`/article/${encodeURIComponent(law)}/${encodeURIComponent(num)}`),
};

export const LANG_LABEL = { fr: "Français", ar: "العربية", derja_ar: "دارجة", derja_latn: "Derja (arabizi)", en: "English" };
export const isRtl = (lang) => lang === "ar" || lang === "derja_ar";
