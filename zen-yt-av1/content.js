// Clean AV1 Enforcer v2.6.0 for Zen Browser.
// Root cause solved:
//   - NEVER block avc1 in HTMLMediaElement.prototype.canPlayType (YouTube uses it as a startup
//     HTML5 sanity check and shows "Your browser can't play this video" if it returns "").
//   - Block vp9/vp09/vp8 AND avc1/avc3/h264 ONLY in MediaSource.isTypeSupported (the DASH
//     adaptive stream selector), leaving av01 + audio (mp4a/opus) 100% enabled!
(function () {
  const pageWin = window.wrappedJSObject;
  if (!pageWin) return;

  try {
    const pref = JSON.stringify({ data: "8192", creation: Date.now() });
    window.localStorage.setItem("yt-player-av1-pref", pref);
  } catch (_) {}

  const isBlockedDashVideo = (t) =>
    t.includes("vp09") ||
    t.includes("vp9") ||
    t.includes("vp8") ||
    t.includes("avc1") ||
    t.includes("avc3") ||
    t.includes("h264");

  // 1. MediaSource.isTypeSupported ONLY (DASH stream selector) -> forces YouTube to pick av01!
  try {
    const ms = pageWin.MediaSource;
    if (ms && typeof ms.isTypeSupported === "function") {
      const origITS = ms.isTypeSupported.bind(ms);
      ms.isTypeSupported = exportFunction(function (type) {
        const t = String(type || "").toLowerCase();
        if (t.includes("av01")) return origITS(type);
        if (isBlockedDashVideo(t)) return false;
        return origITS(type);
      }, pageWin);
    }
  } catch (_) {}

  // 2. MediaCapabilities.decodingInfo -> av01 is powerEfficient=true, vp9/avc1 are false
  try {
    const mc = pageWin.navigator && pageWin.navigator.mediaCapabilities;
    if (mc && typeof mc.decodingInfo === "function") {
      const origDI = mc.decodingInfo.bind(mc);
      mc.decodingInfo = exportFunction(function (config) {
        const ct =
          config && config.video && config.video.contentType
            ? String(config.video.contentType).toLowerCase()
            : "";
        if (ct.includes("av01")) {
          return pageWin.Promise.resolve(
            cloneInto({ supported: true, smooth: true, powerEfficient: true }, pageWin)
          );
        }
        if (isBlockedDashVideo(ct)) {
          return pageWin.Promise.resolve(
            cloneInto({ supported: false, smooth: false, powerEfficient: false }, pageWin)
          );
        }
        return origDI(config);
      }, pageWin);
    }
  } catch (_) {}
})();
