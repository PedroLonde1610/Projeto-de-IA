const $ = s => document.querySelector(s);
const NOME = {alta: "Alta", media: "Média", baixa: "Baixa"};
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const LINKS = [["index.html","Início"],["denunciar.html","Denunciar"],["denuncias.html","Denúncias"],["painel.html","Painel"],["sobre.html","Sobre"]];
const badge = p => `<span class="badge ${p}">Prioridade ${NOME[p] || esc(p)}</span>`;

(function layout(){
  const atual = location.pathname.split("/").pop() || "index.html";
  $("#topo").innerHTML = `<a class="logo" href="index.html">Urb<b>IA</b></a><nav>` +
    LINKS.map(([h,t]) => `<a href="${h}" ${h===atual?'class="ativo" aria-current="page"':""}>${t}</a>`).join("") + `</nav>`;
  $("#rodape").innerHTML = "Protótipo acadêmico da UFV (SIN 323). Em emergência, ligue 193 (Bombeiros) ou 199 (Defesa Civil).";
})();

async function api(url, opts) {
  let r;
  try { r = await fetch(url, opts); }
  catch { throw new Error("Não foi possível conectar ao servidor. Verifique se ele está rodando."); }
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : "Confira os campos e tente de novo.");
  return d;
}
const dataBR = iso => new Date(iso).toLocaleString("pt-BR", {dateStyle: "short", timeStyle: "short"});
