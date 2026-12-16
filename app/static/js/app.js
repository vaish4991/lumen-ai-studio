/* LUMEN — Global Client Utilities */

window.Lumen = {
  toast(message, type = "info") {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.innerHTML = `<span style="flex:1">${this.escapeHtml(message)}</span>`;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 4500);
  },

  escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  },

  async apiFetch(url, options = {}) {
    const resp = await fetch(url, {
      credentials: "same-origin",
      ...options,
    });
    const contentType = resp.headers.get("content-type") || "";
    let data = null;
    if (contentType.includes("application/json")) {
      data = await resp.json();
    } else {
      data = await resp.text();
    }
    if (!resp.ok) {
      const detail =
        (data && typeof data === "object" && (data.detail || data.message)) ||
        (typeof data === "string" && data) ||
        `Request failed (${resp.status})`;
      throw new Error(detail);
    }
    return data;
  },

  renderMarkdown(text) {
    if (window.marked && typeof window.marked.parse === "function") {
      const rawHtml = window.marked.parse(String(text || ""));
      // Strip script tags for safety
      return rawHtml.replace(/<script[\s\S]*?>[\s\S]*?<\/script>/gi, "");
    }
    return this.escapeHtml(text || "").replace(/\n/g, "<br>");
  },

  copyText(text) {
    navigator.clipboard.writeText(text || "").then(
      () => this.toast("Copied to clipboard", "success"),
      () => this.toast("Could not copy text", "error")
    );
  },

  async downloadFile(url, bodyObj, filenameFallback) {
    try {
      const resp = await fetch(url, {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bodyObj),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || "Export failed");
      }
      const blob = await resp.blob();
      const cd = resp.headers.get("content-disposition") || "";
      const match = cd.match(/filename="?([^"]+)"?/);
      const filename = match ? match[1] : filenameFallback;
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      this.toast(`Exported ${filename}`, "success");
    } catch (e) {
      this.toast(e.message, "error");
    }
  },

  renderKnowledgeGraph(containerId, graphData, detailBoxId) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const nodes = (graphData && graphData.nodes) || [];
    const edges = (graphData && graphData.edges) || [];
    if (!nodes.length) {
      container.innerHTML = `<div class="text-muted" style="padding:24px;text-align:center;">No concept graph data available yet.</div>`;
      return;
    }

    const width = 760;
    const height = 360;
    const cx = width / 2;
    const cy = height / 2;
    const radius = Math.min(width, height) * 0.34;

    const positions = {};
    nodes.forEach((n, idx) => {
      if (idx === 0) {
        positions[n.id] = { x: cx, y: cy };
      } else {
        const angle = ((idx - 1) / Math.max(1, nodes.length - 1)) * Math.PI * 2;
        positions[n.id] = {
          x: cx + Math.cos(angle) * radius * 1.25,
          y: cy + Math.sin(angle) * radius * 0.9,
        };
      }
    });

    let svg = `<svg viewBox="0 0 ${width} ${height}" style="width:100%;height:340px;background:#090D18;border-radius:12px;border:1px solid rgba(255,255,255,0.08);">`;
    edges.forEach((e) => {
      const s = positions[e.source];
      const t = positions[e.target];
      if (!s || !t) return;
      svg += `<line x1="${s.x}" y1="${s.y}" x2="${t.x}" y2="${t.y}" stroke="rgba(155,140,255,0.35)" stroke-width="1.5"/>`;
      const mx = (s.x + t.x) / 2;
      const my = (s.y + t.y) / 2;
      if (e.relation) {
        svg += `<text x="${mx}" y="${my - 4}" fill="#9AA6B8" font-size="10" text-anchor="middle">${this.escapeHtml(e.relation)}</text>`;
      }
    });

    nodes.forEach((n, idx) => {
      const pos = positions[n.id];
      const isRoot = idx === 0;
      const fill = isRoot ? "#9B8CFF" : "#182235";
      const stroke = isRoot ? "#6BE7CF" : "#9B8CFF";
      const textFill = isRoot ? "#090D18" : "#F4F5FA";
      svg += `<g class="kg-node" data-idx="${idx}" style="cursor:pointer;">`;
      svg += `<rect x="${pos.x - 74}" y="${pos.y - 18}" width="148" height="36" rx="10" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>`;
      const label = (n.label || n.id || "").slice(0, 20);
      svg += `<text x="${pos.x}" y="${pos.y + 4}" fill="${textFill}" font-size="12" font-weight="600" text-anchor="middle">${this.escapeHtml(label)}</text>`;
      svg += `</g>`;
    });
    svg += `</svg>`;
    container.innerHTML = svg;

    container.querySelectorAll(".kg-node").forEach((el) => {
      el.addEventListener("click", () => {
        const node = nodes[Number(el.dataset.idx)];
        const box = document.getElementById(detailBoxId);
        if (box && node) {
          box.innerHTML = `<strong>${this.escapeHtml(node.label || node.id)}</strong><p class="text-muted" style="margin:6px 0 0;">${this.escapeHtml(node.description || "Extracted concept from source.")}</p>`;
        }
      });
    });
  },
};

document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide) window.lucide.createIcons();

  const sidebar = document.getElementById("sidebar");
  const collapseBtn = document.getElementById("sidebar-collapse-btn");
  const mobileBtn = document.getElementById("mobile-menu-btn");

  if (collapseBtn && sidebar) {
    collapseBtn.addEventListener("click", () => {
      sidebar.classList.toggle("collapsed");
    });
  }
  if (mobileBtn && sidebar) {
    mobileBtn.addEventListener("click", () => {
      sidebar.classList.toggle("mobile-open");
    });
  }

  const logoutBtn = document.getElementById("logout-btn");
  if (logoutBtn) {
    logoutBtn.addEventListener("click", async () => {
      await Lumen.apiFetch("/api/auth/logout", { method: "POST" });
      window.location.href = "/";
    });
  }

  // Generic tab switching
  document.querySelectorAll("[data-tab-group]").forEach((group) => {
    const groupName = group.dataset.tabGroup;
    group.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        group.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const target = btn.dataset.tabTarget;
        document
          .querySelectorAll(`.tab-panel[data-tab-panel="${groupName}"]`)
          .forEach((p) => p.classList.toggle("active", p.id === target));
      });
    });
  });
});
