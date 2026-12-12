(function () {
  "use strict";

  var config = JSON.parse(document.getElementById("app-config").textContent);
  var EMOTIONS = config.emotions;
  var GROUPS = config.groups;

  var el = {
    status: document.getElementById("model-status"),
    limit: document.getElementById("limit-mb"),
    tabUpload: document.getElementById("tab-upload"),
    tabCamera: document.getElementById("tab-camera"),
    panelUpload: document.getElementById("panel-upload"),
    panelCamera: document.getElementById("panel-camera"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    video: document.getElementById("video"),
    videoPlaceholder: document.getElementById("video-placeholder"),
    camStart: document.getElementById("camera-start"),
    camShot: document.getElementById("camera-shot"),
    camStop: document.getElementById("camera-stop"),
    sensitivity: document.getElementById("sensitivity"),
    banner: document.getElementById("banner"),
    bannerTitle: document.getElementById("banner-title"),
    bannerText: document.getElementById("banner-text"),
    bannerHint: document.getElementById("banner-hint"),
    empty: document.getElementById("empty"),
    loading: document.getElementById("loading"),
    result: document.getElementById("result"),
    canvas: document.getElementById("canvas"),
    warnings: document.getElementById("warnings"),
    timing: document.getElementById("timing"),
    summary: document.getElementById("summary"),
    faces: document.getElementById("faces")
  };

  var state = { maxBytes: 10 * 1024 * 1024, stream: null, busy: false, previewUrl: null };

  function currentMode() {
    return document.querySelector('input[name="mode"]:checked').value;
  }

  function show(node, visible) {
    node.hidden = !visible;
  }

  function showBanner(title, text, hint, isWarn) {
    el.bannerTitle.textContent = title;
    el.bannerText.textContent = text ? " " + text : "";
    el.bannerHint.textContent = hint || "";
    el.banner.classList.toggle("is-warn", !!isWarn);
    show(el.banner, true);
  }

  function hideBanner() {
    show(el.banner, false);
  }

  function setBusy(busy) {
    state.busy = busy;
    show(el.loading, busy);
    if (busy) {
      show(el.empty, false);
    }
    el.camShot.disabled = busy || !state.stream;
  }

  function checkHealth() {
    return fetch("/api/health", { cache: "no-store" })
      .then(function (response) { return response.json(); })
      .then(function (data) {
        if (data.limits) {
          state.maxBytes = data.limits.max_upload_mb * 1024 * 1024;
          el.limit.textContent = String(data.limits.max_upload_mb);
        }
        var model = data.model || {};
        if (model.status === "ready") {
          el.status.textContent = "Модель готова";
          el.status.className = "chip chip-ok";
        } else if (model.status === "not_loaded") {
          el.status.textContent = "Модель загрузится при первом запросе";
          el.status.className = "chip chip-ok";
        } else {
          el.status.textContent = "Модель недоступна";
          el.status.className = "chip chip-bad";
          showBanner("Модель не загружена.", model.message || "", "Скопируйте selected_model.keras в папку models и обновите страницу.", false);
        }
        if (data.detector && data.detector.status !== "ready") {
          showBanner("Не работает поиск лиц.", data.detector.message || "", "Режим «Изображение — одно лицо» продолжит работать.", true);
        }
      })
      .catch(function () {
        el.status.textContent = "Нет связи с приложением";
        el.status.className = "chip chip-bad";
      });
  }

  function setTab(name) {
    var upload = name === "upload";
    el.tabUpload.classList.toggle("is-active", upload);
    el.tabCamera.classList.toggle("is-active", !upload);
    el.tabUpload.setAttribute("aria-selected", String(upload));
    el.tabCamera.setAttribute("aria-selected", String(!upload));
    show(el.panelUpload, upload);
    show(el.panelCamera, !upload);
    if (upload) {
      stopCamera();
    }
  }

  function handleFile(file) {
    hideBanner();
    if (!file) {
      return;
    }
    if (file.size === 0) {
      showBanner("Файл пустой.", "", "Выберите другой файл с изображением.", false);
      return;
    }
    if (file.type && file.type.indexOf("image/") !== 0) {
      showBanner("Это не изображение.", "Тип файла: " + file.type + ".", "Загрузите JPEG, PNG, BMP или WEBP.", false);
      return;
    }
    if (file.size > state.maxBytes) {
      showBanner("Файл слишком большой.", "Максимум — " + Math.round(state.maxBytes / 1048576) + " МБ.", "Уменьшите изображение или сожмите его.", false);
      return;
    }
    analyze(file, URL.createObjectURL(file));
  }

  function analyze(blob, previewUrl) {
    if (state.busy) {
      return;
    }
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
    }
    state.previewUrl = previewUrl;
    hideBanner();
    setBusy(true);
    show(el.result, false);

    var url = "/api/analyze?mode=" + encodeURIComponent(currentMode()) + "&sensitivity=" + encodeURIComponent(el.sensitivity.value);
    var failed = false;

    fetch(url, {
      method: "POST",
      headers: { "Content-Type": blob.type || "application/octet-stream" },
      body: blob
    })
      .then(function (response) {
        return response.json().then(
          function (body) { return { ok: response.ok, body: body }; },
          function () { return { ok: false, body: { error: { message: "Сервер вернул неожиданный ответ." } } }; }
        );
      })
      .then(function (reply) {
        if (!reply.ok) {
          failed = true;
          var error = (reply.body && reply.body.error) || {};
          showBanner("Не удалось обработать изображение.", error.message || "", error.hint || "", false);
          show(el.empty, true);
          return null;
        }
        return render(reply.body, previewUrl);
      })
      .catch(function () {
        failed = true;
        showBanner("Нет связи с приложением.", "", "Проверьте, что run_app.py запущен, и повторите попытку.", false);
        show(el.empty, true);
      })
      .then(function () {
        setBusy(false);
        if (failed) {
          show(el.result, false);
        }
      });
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function render(data, previewUrl) {
    return loadImage(previewUrl).then(function (image) {
      drawResult(image, data);
      renderWarnings(data.warnings || []);
      renderSummary(data.summary);
      renderFaces(data.faces || []);
      var t = data.timing_ms || {};
      el.timing.textContent = "Изображение " + data.image.width + "×" + data.image.height +
        " · обработка " + t.total + " мс (чтение " + t.decode + ", поиск лиц " + t.detection + ", модель " + t.inference + ")";
      show(el.result, true);
    });
  }

  function loadImage(url) {
    return new Promise(function (resolve, reject) {
      var image = new Image();
      image.onload = function () { resolve(image); };
      image.onerror = function () { reject(new Error("image")); };
      image.src = url;
    });
  }

  function drawResult(image, data) {
    var maxWidth = Math.min(900, el.canvas.parentElement.clientWidth || 900);
    var width = Math.min(maxWidth, data.image.width);
    var scale = width / data.image.width;
    var height = Math.round(data.image.height * scale);
    var ratio = window.devicePixelRatio || 1;

    el.canvas.width = Math.round(width * ratio);
    el.canvas.height = Math.round(height * ratio);
    el.canvas.style.width = width + "px";
    el.canvas.style.height = height + "px";

    var ctx = el.canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.drawImage(image, 0, 0, width, height);

    var colors = {
      positive: cssVar("--positive") || "#1f8a4c",
      neutral: cssVar("--neutral") || "#5b6f8f",
      negative: cssVar("--negative") || "#c4452d"
    };
    var fontSize = Math.max(12, Math.min(18, Math.round(width / 45)));
    ctx.font = "600 " + fontSize + "px system-ui, Arial, sans-serif";
    ctx.textBaseline = "middle";

    data.faces.forEach(function (face) {
      var box = face.box;
      var x = box.x * scale;
      var y = box.y * scale;
      var w = box.w * scale;
      var h = box.h * scale;
      var color = colors[face.group] || colors.neutral;

      ctx.lineWidth = 3;
      ctx.strokeStyle = color;
      ctx.strokeRect(x, y, w, h);

      var label = face.id + " · " + face.emotion_ru + " " + Math.round(face.confidence * 100) + "%" + (face.uncertain ? " ?" : "");
      var labelHeight = fontSize + 10;
      var labelWidth = ctx.measureText(label).width + 12;
      var labelY = y - labelHeight >= 0 ? y - labelHeight : y;
      var labelX = Math.min(Math.max(0, x), Math.max(0, width - labelWidth));

      ctx.fillStyle = color;
      ctx.fillRect(labelX, labelY, labelWidth, labelHeight);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, labelX + 6, labelY + labelHeight / 2 + 1);
    });
  }

  function renderWarnings(items) {
    el.warnings.textContent = "";
    items.forEach(function (text) {
      var li = document.createElement("li");
      li.textContent = text;
      el.warnings.appendChild(li);
    });
  }

  function node(tag, className, text) {
    var item = document.createElement(tag);
    if (className) {
      item.className = className;
    }
    if (text !== undefined) {
      item.textContent = text;
    }
    return item;
  }

  function renderSummary(summary) {
    el.summary.textContent = "";
    if (!summary.faces_count) {
      el.summary.appendChild(node("p", "summary-note", "Лица не найдены — сводки нет."));
      return;
    }
    var grid = node("div", "summary-grid");
    ["positive", "neutral", "negative"].forEach(function (group) {
      var info = summary.by_group[group];
      var stat = node("div", "stat " + group);
      stat.appendChild(node("div", "stat-value", info.share + "%"));
      stat.appendChild(node("div", "stat-label", "Эмоции: " + GROUPS[group] + " (" + info.count + " из " + summary.faces_count + ")"));
      grid.appendChild(stat);
    });
    el.summary.appendChild(grid);

    var bar = node("div", "share-bar");
    ["positive", "neutral", "negative"].forEach(function (group) {
      var part = node("span", group);
      part.style.width = summary.by_group[group].share + "%";
      bar.appendChild(part);
    });
    el.summary.appendChild(bar);

    var counts = EMOTIONS
      .filter(function (item) { return summary.by_emotion[item.key] > 0; })
      .map(function (item) { return item.label + " — " + summary.by_emotion[item.key]; })
      .join(", ");
    el.summary.appendChild(node("p", "summary-note", "Всего лиц: " + summary.faces_count + ". По эмоциям: " + counts + "."));
  }

  function renderFaces(faces) {
    el.faces.textContent = "";
    if (!faces.length) {
      el.faces.appendChild(node("p", "summary-note", "Лица не найдены."));
      return;
    }
    faces.forEach(function (face) {
      var card = node("div", "face");
      var head = node("div", "face-head");
      var title = node("span", "face-title");
      title.appendChild(node("span", "dot " + face.group));
      title.appendChild(document.createTextNode("Лицо " + face.id + ": " + face.emotion_ru + " " + Math.round(face.confidence * 100) + "%"));
      head.appendChild(title);
      if (face.uncertain) {
        head.appendChild(node("span", "badge", "ненадёжно"));
      }
      card.appendChild(head);

      var bars = node("div", "bars");
      EMOTIONS.slice()
        .sort(function (a, b) { return face.probabilities[b.key] - face.probabilities[a.key]; })
        .forEach(function (item, index) {
          var value = face.probabilities[item.key];
          var row = node("div", "bar" + (index === 0 ? " is-top" : ""));
          row.appendChild(node("span", "bar-label", item.label));
          var track = node("span", "bar-track");
          var fill = node("span", "bar-fill");
          fill.style.display = "block";
          fill.style.width = (value * 100).toFixed(1) + "%";
          track.appendChild(fill);
          row.appendChild(track);
          row.appendChild(node("span", "bar-value", (value * 100).toFixed(1) + "%"));
          bars.appendChild(row);
        });
      card.appendChild(bars);
      el.faces.appendChild(card);
    });
  }

  function cameraErrorText(error) {
    var name = error && error.name;
    if (name === "NotAllowedError" || name === "SecurityError") {
      return ["Доступ к камере запрещён.", "Разрешите доступ к камере в настройках браузера и нажмите «Включить камеру» ещё раз."];
    }
    if (name === "NotFoundError" || name === "OverconstrainedError") {
      return ["Камера не найдена.", "Подключите камеру или загрузите фото из файла."];
    }
    if (name === "NotReadableError") {
      return ["Камера занята другим приложением.", "Закройте программу, которая использует камеру, и повторите."];
    }
    return ["Не удалось включить камеру.", "Загрузите фото из файла или повторите попытку."];
  }

  function startCamera() {
    hideBanner();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showBanner("Камера недоступна в этом браузере.", "", "Откройте приложение по адресу http://127.0.0.1:5000 в современном браузере.", false);
      return;
    }
    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
      .then(function (stream) {
        state.stream = stream;
        el.video.srcObject = stream;
        el.video.classList.add("is-on");
        show(el.videoPlaceholder, false);
        el.camStart.disabled = true;
        el.camStop.disabled = false;
        el.camShot.disabled = state.busy;
      })
      .catch(function (error) {
        var text = cameraErrorText(error);
        showBanner(text[0], "", text[1], false);
      });
  }

  function stopCamera() {
    if (state.stream) {
      state.stream.getTracks().forEach(function (track) { track.stop(); });
    }
    state.stream = null;
    el.video.srcObject = null;
    el.video.classList.remove("is-on");
    show(el.videoPlaceholder, true);
    el.camStart.disabled = false;
    el.camStop.disabled = true;
    el.camShot.disabled = true;
  }

  function takeShot() {
    if (!state.stream || el.video.readyState < 2 || !el.video.videoWidth) {
      showBanner("Камера ещё не готова.", "", "Подождите секунду и повторите.", true);
      return;
    }
    var canvas = document.createElement("canvas");
    canvas.width = el.video.videoWidth;
    canvas.height = el.video.videoHeight;
    canvas.getContext("2d").drawImage(el.video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(function (blob) {
      if (!blob) {
        showBanner("Не удалось сделать снимок.", "", "Повторите попытку.", false);
        return;
      }
      analyze(blob, URL.createObjectURL(blob));
    }, "image/jpeg", 0.92);
  }

  el.tabUpload.addEventListener("click", function () { setTab("upload"); });
  el.tabCamera.addEventListener("click", function () { setTab("camera"); });
  el.fileInput.addEventListener("change", function () {
    handleFile(el.fileInput.files[0]);
    el.fileInput.value = "";
  });
  el.dropzone.addEventListener("keydown", function (event) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      el.fileInput.click();
    }
  });
  ["dragenter", "dragover"].forEach(function (name) {
    el.dropzone.addEventListener(name, function (event) {
      event.preventDefault();
      el.dropzone.classList.add("is-over");
    });
  });
  ["dragleave", "drop"].forEach(function (name) {
    el.dropzone.addEventListener(name, function (event) {
      event.preventDefault();
      el.dropzone.classList.remove("is-over");
    });
  });
  el.dropzone.addEventListener("drop", function (event) {
    var files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length > 1) {
      showBanner("Выбрано несколько файлов.", "Будет обработан только первый.", "", true);
    }
    handleFile(files && files[0]);
  });
  el.camStart.addEventListener("click", startCamera);
  el.camStop.addEventListener("click", stopCamera);
  el.camShot.addEventListener("click", takeShot);
  window.addEventListener("beforeunload", stopCamera);

  checkHealth();
})();
