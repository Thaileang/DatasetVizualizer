const STORAGE_KEY = "datasetviz.magnitude";
export const DEFAULT_MAGNITUDE_URL = "http://127.0.0.1:10100/inference/v1";

function loadConfig() {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(STORAGE_KEY) || "{}");
    return {
      baseUrl: parsed.baseUrl || DEFAULT_MAGNITUDE_URL,
      model: parsed.model || "",
      modelName: parsed.modelName || "",
      reasoningEffort: parsed.reasoningEffort ?? "none",
      connected: Boolean(parsed.connected && parsed.model),
    };
  } catch {
    return {
      baseUrl: DEFAULT_MAGNITUDE_URL,
      model: "",
      modelName: "",
      reasoningEffort: "none",
      connected: false,
    };
  }
}

function saveConfig(cfg) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg));
  } catch {
    // Ignore storage quota / private mode errors
  }
}

export function setStatusBanner(el, text, kind = "") {
  el.textContent = text;
  el.className = `status-banner${kind ? ` ${kind}` : ""}`;
}

export function initMagnitudeSettings({ apiJson, showToast, onConfigChange }) {
  const config = loadConfig();
  let sessionApiKey = "";
  let loadedModels = [];

  const els = {
    settingsBtns: Array.from(document.querySelectorAll(".js-open-settings")),
    connDots: Array.from(document.querySelectorAll(".js-conn-dot")),
    modal: document.getElementById("magnitude-settings-modal"),
    closeBtn: document.getElementById("close-settings-btn"),
    urlInput: document.getElementById("magnitude-url-input"),
    apiKeyInput: document.getElementById("magnitude-key-input"),
    connectBtn: document.getElementById("magnitude-connect-btn"),
    statusBanner: document.getElementById("magnitude-status-banner"),
    modelSelect: document.getElementById("magnitude-model-select"),
    reasoningSelect: document.getElementById("magnitude-reasoning-select"),
    saveBtn: document.getElementById("save-settings-btn"),
  };

  function renderIndicators() {
    const ok = Boolean(config.connected && config.model);
    els.connDots.forEach((dot) => dot.classList.toggle("connected", ok));
    els.settingsBtns.forEach((btn) => {
      btn.title = ok
        ? `Magnitude connected: ${config.modelName || config.model}`
        : "Magnitude Settings (not connected)";
    });
  }

  function populateModelSelect(models) {
    loadedModels = models;
    els.modelSelect.innerHTML = "";
    if (!models.length) {
      els.modelSelect.innerHTML = `<option value="">No models available in Magnitude</option>`;
      return;
    }
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      const visionTag = m.supports_vision ? "Vision" : "Text only";
      opt.textContent = `${m.name} (${visionTag})`;
      els.modelSelect.appendChild(opt);
    }
    if (config.model && models.some((m) => m.id === config.model)) {
      els.modelSelect.value = config.model;
    } else {
      const firstVision = models.find((m) => m.supports_vision) || models[0];
      els.modelSelect.value = firstVision.id;
    }
  }

  async function testConnect() {
    const baseUrl = els.urlInput.value.trim() || DEFAULT_MAGNITUDE_URL;
    const apiKey = els.apiKeyInput.value.trim();
    els.connectBtn.disabled = true;
    setStatusBanner(els.statusBanner, "Connecting to Magnitude...", "");
    try {
      const resp = await apiJson("/api/magnitude/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ base_url: baseUrl, api_key: apiKey }),
      });
      els.urlInput.value = resp.base_url;
      populateModelSelect(resp.models || []);
      const count = (resp.models || []).length;
      setStatusBanner(
        els.statusBanner,
        count
          ? `Connected to ${resp.base_url} (${count} ${count === 1 ? "model" : "models"} found).`
          : `Connected to ${resp.base_url}, but no models are installed in Magnitude.`,
        count ? "ok" : "err"
      );
    } catch (err) {
      setStatusBanner(els.statusBanner, `Connection failed: ${err.message}`, "err");
    } finally {
      els.connectBtn.disabled = false;
    }
  }

  function open() {
    els.urlInput.value = config.baseUrl || DEFAULT_MAGNITUDE_URL;
    els.apiKeyInput.value = sessionApiKey;
    els.reasoningSelect.value = config.reasoningEffort || "none";
    if (loadedModels.length) {
      populateModelSelect(loadedModels);
    } else if (config.model) {
      els.modelSelect.innerHTML = `<option value="${config.model}">${config.modelName || config.model}</option>`;
    } else {
      els.modelSelect.innerHTML = `<option value="">Click Connect to load models...</option>`;
    }
    setStatusBanner(
      els.statusBanner,
      config.connected && config.model
        ? `Connected: ${config.modelName || config.model} (${config.baseUrl})`
        : "Not connected. Click Connect to query your local Magnitude server.",
      config.connected && config.model ? "ok" : ""
    );
    els.modal.classList.remove("hidden");
  }

  function close() {
    els.modal.classList.add("hidden");
  }

  els.settingsBtns.forEach((btn) => btn.addEventListener("click", open));
  els.closeBtn.addEventListener("click", close);
  els.modal.addEventListener("click", (e) => {
    if (e.target === els.modal) close();
  });
  els.connectBtn.addEventListener("click", testConnect);

  els.saveBtn.addEventListener("click", () => {
    const modelId = els.modelSelect.value.trim();
    if (!modelId) {
      setStatusBanner(els.statusBanner, "Connect and select a Magnitude model first.", "err");
      return;
    }
    const chosen = loadedModels.find((m) => m.id === modelId);
    config.baseUrl = els.urlInput.value.trim() || DEFAULT_MAGNITUDE_URL;
    config.model = modelId;
    config.modelName = chosen ? chosen.name : config.modelName || modelId;
    config.reasoningEffort = els.reasoningSelect.value;
    config.connected = true;
    sessionApiKey = els.apiKeyInput.value.trim();
    saveConfig(config);
    renderIndicators();
    close();
    if (onConfigChange) onConfigChange();
    showToast(`Magnitude connected: ${config.modelName}`);
  });

  renderIndicators();

  return {
    open,
    close,
    getConfig: () => ({ ...config, apiKey: sessionApiKey }),
    isConnected: () => Boolean(config.connected && config.model),
  };
}
