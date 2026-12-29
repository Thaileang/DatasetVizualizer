const STORAGE_KEY = "datasetviz.autosave";

export function loadAutoSavePreference(defaultValue = true) {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === null) return defaultValue;
    return raw === "true";
  } catch {
    return defaultValue;
  }
}

export function saveAutoSavePreference(enabled) {
  try {
    window.localStorage.setItem(STORAGE_KEY, String(Boolean(enabled)));
  } catch {
    // Ignore storage errors (private mode / restricted origin)
  }
}

/**
 * Debounced, single-flight auto-save controller for annotation edits.
 * Coalesces rapid changes, re-saves if edits arrive mid-flight, and flushes
 * cleanly before image navigation or closing the annotator.
 */
export function createAutoSaveController({
  delayMs = 600,
  isDirty,
  performSave,
  onStateChange,
  initialEnabled = loadAutoSavePreference(true),
}) {
  let enabled = Boolean(initialEnabled);
  let timerId = null;
  let inFlight = null;
  let rerunAfterFlight = false;

  function clearTimer() {
    if (timerId !== null) {
      window.clearTimeout(timerId);
      timerId = null;
    }
  }

  function notify() {
    if (onStateChange) onStateChange({ enabled, saving: Boolean(inFlight) });
  }

  async function runSave(options) {
    clearTimer();
    if (inFlight) {
      if (isDirty()) rerunAfterFlight = true;
      return inFlight;
    }
    if (!isDirty() && !options?.force) return true;

    const task = (async () => {
      let ok = true;
      do {
        rerunAfterFlight = false;
        ok = await performSave(options);
        if (!ok) {
          rerunAfterFlight = false;
          break;
        }
      } while (rerunAfterFlight && isDirty());
      return ok;
    })();

    inFlight = task;
    notify();
    try {
      return await task;
    } finally {
      inFlight = null;
      notify();
    }
  }

  function schedule() {
    if (!enabled || !isDirty()) return;
    if (inFlight) {
      rerunAfterFlight = true;
      return;
    }
    clearTimer();
    timerId = window.setTimeout(() => {
      timerId = null;
      if (enabled && isDirty()) {
        runSave({ silent: true, force: false });
      }
    }, delayMs);
  }

  async function flush() {
    clearTimer();
    if (inFlight) {
      if (isDirty()) rerunAfterFlight = true;
      const ok = await inFlight;
      if (!ok) return false;
    }
    if (!isDirty()) return true;
    return runSave({ silent: true, force: false });
  }

  function saveNow() {
    return runSave({ silent: false, force: true });
  }

  function setEnabled(next) {
    enabled = Boolean(next);
    saveAutoSavePreference(enabled);
    if (!enabled) {
      clearTimer();
    } else if (isDirty()) {
      runSave({ silent: true, force: false });
    }
    notify();
  }

  function cancelPending() {
    clearTimer();
    rerunAfterFlight = false;
  }

  return {
    get enabled() {
      return enabled;
    },
    get saving() {
      return Boolean(inFlight);
    },
    schedule,
    flush,
    saveNow,
    setEnabled,
    cancelPending,
  };
}
