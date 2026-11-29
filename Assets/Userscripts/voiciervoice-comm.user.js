// ==UserScript==
// @name         VoicierVoice Comm Bridge
// @namespace    https://github.com/WoaShi/VoicierVoice
// @version      1.6.0
// @description  Intercepts isolated WebRTC remote audio tracks in Oopz, KOOK, and Discord (including Flutter/Agora/TRTC Web Audio) for per-speaker VoicierVoice real-time denoising.
// @author       VoicierVoice
// @match        https://web.oopz.cn/*
// @match        https://oopz.cn/*
// @match        https://discord.com/*
// @match        https://ptb.discord.com/*
// @match        https://canary.discord.com/*
// @match        https://www.kookapp.cn/*
// @match        https://kookapp.cn/*
// @run-at       document-start
// @grant        none
// ==/UserScript==

(function () {
    'use strict';

    const VV_BRIDGE_MARKER = 'VoicierVoice-Comm-Bridge-v1';
    const WS_ENDPOINT = 'ws://127.0.0.1:41957/';
    const NativeWebSocket = window.WebSocket;
    const nativeFetch = typeof window.fetch === 'function' ? window.fetch.bind(window) : null;

    if (window.__voicierVoiceCommBridgeInstalled) {
        return;
    }
    window.__voicierVoiceCommBridgeInstalled = VV_BRIDGE_MARKER;

    function detectPlatform() {
        const host = (window.location && window.location.hostname || '').toLowerCase();
        if (host.includes('oopz')) return 'oopz';
        if (host.includes('kook')) return 'kook';
        if (host.includes('discord')) return 'discord';
        return 'unknown';
    }

    const PLATFORM = detectPlatform();

    // =========================================================================
    // 1. WebSocket Client to Local VoicierVoice Daemon
    // =========================================================================
    let ws = null;
    let wsOpen = false;
    let bridgePassthroughForced = false;
    let reconnectDelayMs = 1000;
    let reconnectTimer = null;

    function isBridgeAudioActive() {
        return wsOpen && ws && ws.readyState === WebSocket.OPEN && !bridgePassthroughForced;
    }

    function sendJson(payload) {
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        try {
            ws.send(JSON.stringify(payload));
        } catch (_) {
            // Ignore transient send errors.
        }
    }

    function scheduleReconnect() {
        if (reconnectTimer !== null) return;
        const delay = reconnectDelayMs;
        reconnectDelayMs = Math.min(5000, Math.round(reconnectDelayMs * 1.5));
        reconnectTimer = window.setTimeout(() => {
            reconnectTimer = null;
            connectWebSocket();
        }, delay);
    }

    function connectWebSocket() {
        if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
            return;
        }

        try {
            ws = new NativeWebSocket(WS_ENDPOINT);
            ws.binaryType = 'arraybuffer';
        } catch (_) {
            wsOpen = false;
            syncAllMediaElementsMuteState();
            scheduleReconnect();
            return;
        }

        ws.addEventListener('open', () => {
            wsOpen = true;
            bridgePassthroughForced = false;
            reconnectDelayMs = 1000;
            console.info('[VoicierVoice] Connected bridge for platform:', PLATFORM);
            sendJson({
                type: 'hello',
                marker: VV_BRIDGE_MARKER,
                platform: PLATFORM,
                url: window.location ? window.location.href : '',
                title: document ? document.title : ''
            });
            pushDomState(true);
            syncAllMediaElementsMuteState();
        });

        ws.addEventListener('message', (ev) => {
            if (typeof ev.data !== 'string') return;
            try {
                const msg = JSON.parse(ev.data);
                if (msg && msg.type === 'passthrough_restore') {
                    bridgePassthroughForced = !!msg.enabled;
                    syncAllMediaElementsMuteState();
                } else if (msg && msg.type === 'focus_tab') {
                    try { window.focus(); } catch (_) {}
                } else if (msg && msg.type === 'ping') {
                    sendJson({ type: 'pong', platform: PLATFORM });
                }
            } catch (_) {
                // Ignore malformed messages.
            }
        });

        const handleDisconnect = () => {
            wsOpen = false;
            bridgePassthroughForced = false;
            syncAllMediaElementsMuteState();
            scheduleReconnect();
        };

        ws.addEventListener('close', handleDisconnect);
        ws.addEventListener('error', handleDisconnect);
    }

    // =========================================================================
    // 2. Shared AudioContext + Inline Blob AudioWorklet
    // =========================================================================
    const WORKLET_CODE = `
class VvPcmExtractorProcessor extends AudioWorkletProcessor {
    constructor(options) {
        super();
        const opts = (options && options.processorOptions) || {};
        this._slot = opts.trackSlot | 0;
        this._buf = new Float32Array(480);
        this._pos = 0;
        this._energySum = 0;
        this._stopped = false;
        this.port.onmessage = (e) => {
            if (e.data && e.data.cmd === 'stop') {
                this._stopped = true;
            }
        };
    }

    process(inputs) {
        if (this._stopped) return false;
        const input = inputs[0];
        if (!input || input.length === 0) return true;
        const ch0 = input[0];
        if (!ch0 || ch0.length === 0) return true;
        const ch1 = input.length > 1 ? input[1] : null;
        const n = ch0.length;

        for (let i = 0; i < n; i++) {
            const s = ch1 ? 0.5 * (ch0[i] + ch1[i]) : ch0[i];
            this._buf[this._pos++] = s;
            this._energySum += s * s;

            if (this._pos >= this._buf.length) {
                const out = this._buf;
                const rms = Math.sqrt(this._energySum / out.length);
                this._buf = new Float32Array(480);
                this._pos = 0;
                this._energySum = 0;
                this.port.postMessage({ slot: this._slot, sr: sampleRate, rms: rms, samples: out.buffer }, [out.buffer]);
            }
        }
        return true;
    }
}
registerProcessor('vv-pcm-extractor', VvPcmExtractorProcessor);
`;

    let sharedAudioCtx = null;
    let workletReadyPromise = null;
    let silentSinkGain = null;

    function getOrCreateAudioContext() {
        if (!sharedAudioCtx) {
            const Ctx = window.AudioContext || window.webkitAudioContext;
            if (!Ctx) return null;
            sharedAudioCtx = new Ctx({ latencyHint: 'interactive' });
            sharedAudioCtx.__vvInternalAudioCtx = true;
            silentSinkGain = sharedAudioCtx.createGain();
            silentSinkGain.gain.value = 0.0;
            silentSinkGain.connect(sharedAudioCtx.destination);
        }

        if (sharedAudioCtx.state === 'suspended') {
            sharedAudioCtx.resume().catch(() => {});
        }

        return sharedAudioCtx;
    }

    function ensureWorkletLoaded(ctx) {
        if (!ctx || !ctx.audioWorklet || typeof Blob === 'undefined') {
            return Promise.resolve(false);
        }
        if (!workletReadyPromise) {
            try {
                const blob = new Blob([WORKLET_CODE], { type: 'application/javascript' });
                const url = URL.createObjectURL(blob);
                workletReadyPromise = ctx.audioWorklet.addModule(url)
                    .then(() => {
                        URL.revokeObjectURL(url);
                        return true;
                    })
                    .catch(() => {
                        try { URL.revokeObjectURL(url); } catch (_) {}
                        return false;
                    });
            } catch (_) {
                workletReadyPromise = Promise.resolve(false);
            }
        }
        return workletReadyPromise;
    }

    function sendAudioFrameBinary(trackSlot, sampleRate, samplesFloat32) {
        if (!isBridgeAudioActive()) return;
        const rec = slotToTrack.get(trackSlot);
        if (!rec || rec.suppressed) return;
        const packet = new ArrayBuffer(12 + samplesFloat32.byteLength);
        const view = new DataView(packet);
        view.setUint8(0, 0x56);
        view.setUint8(1, 0x56);
        view.setUint8(2, 0x41);
        view.setUint8(3, 0x31);
        view.setUint16(4, trackSlot & 0xFFFF, true);
        view.setUint16(6, 1, true);
        view.setUint32(8, sampleRate >>> 0, true);
        new Float32Array(packet, 12).set(samplesFloat32);

        try {
            if (ws.bufferedAmount < 512 * 1024) {
                ws.send(packet);
            }
        } catch (_) {
            // Drop frame under backpressure.
        }
    }

    // =========================================================================
    // 3. Per-Track WebRTC Interception (Constructor + Prototype Hooks)
    // =========================================================================
    let nextTrackSlot = 1;
    const capturedTracks = new Map(); // track.id -> record
    const slotToTrack = new Map();    // slot -> record
    const peerConnections = new Set();
    const hookedPeerConnections = new WeakSet();
    const sdpTrackHints = new Map();       // trackId / msid / cname -> hint string
    const rtcTrackToUid = new Map();       // mediaStreamTrack.id -> SDK userId/uid string
    const trackedTrtcClients = new Set();
    let activeSdkSessionCount = 0;
    const activeSdkRemoteTrackIds = new Set();
    const sdkUidPrimaryTrackId = new Map(); // sdkUid -> preferred MediaStreamTrack.id

    function wrapTrtcLib(lib) {
        if (!lib || typeof lib !== 'object' || lib.__vvWrapped) return lib;
        if (typeof lib.create === 'function') {
            const origCreate = lib.create.bind(lib);
            lib.create = function (...args) {
                const client = origCreate(...args);
                if (client && typeof client === 'object') {
                    trackedTrtcClients.add(client);
                }
                return client;
            };
            try { lib.__vvWrapped = true; } catch (_) {}
        }
        return lib;
    }

    if (window.TRTC) {
        wrapTrtcLib(window.TRTC);
    } else {
        try {
            let trtcValue = undefined;
            Object.defineProperty(window, 'TRTC', {
                configurable: true,
                enumerable: true,
                get: () => trtcValue,
                set: (v) => {
                    trtcValue = wrapTrtcLib(v);
                }
            });
        } catch (_) {}
    }

    function isLocalSenderTrack(trackId) {
        if (!trackId) return false;
        for (const pc of peerConnections) {
            try {
                if (typeof pc.getSenders === 'function') {
                    const senders = pc.getSenders();
                    for (const s of senders) {
                        if (s && s.track && s.track.id === trackId) {
                            return true;
                        }
                    }
                }
            } catch (_) {}
        }
        return false;
    }

    function isTransceiverReceivingAudio(tr) {
        if (!tr || tr.stopped) return false;
        const track = tr.receiver && tr.receiver.track;
        if (!track || track.kind !== 'audio' || track.readyState !== 'live') return false;
        return tr.currentDirection === 'recvonly' || tr.currentDirection === 'sendrecv';
    }

    function isLiveRemoteAudioTrack(track) {
        return !!(track && track.kind === 'audio' && track.readyState === 'live' && !isLocalSenderTrack(track.id));
    }

    function recordTrackUid(track, uid) {
        if (!track || !track.id || uid === undefined || uid === null) return;
        const uidStr = String(uid).trim();
        if (!uidStr || uidStr === '0') return;
        rtcTrackToUid.set(track.id, uidStr);
    }

    let activeAgoraChannelId = '';
    let irisEventHits = 0;

    function wrapIrisCoreLib(lib) {
        if (!lib || typeof lib !== 'object' || lib.__vvWrapped) return lib;
        if (typeof lib.createIrisEventHandler === 'function') {
            const origCreateHandler = lib.createIrisEventHandler.bind(lib);
            lib.createIrisEventHandler = function (cb) {
                if (typeof cb === 'function') {
                    const wrappedCb = function (eventParam) {
                        try {
                            irisEventHits++;
                            if (eventParam && typeof eventParam.data === 'string' && eventParam.data.length >= 2) {
                                ingestJsonTextSafe(eventParam.data);
                            }
                            if (eventParam && Array.isArray(eventParam.buffer)) {
                                for (const bufItem of eventParam.buffer) {
                                    if (typeof Uint8Array !== 'undefined' && bufItem instanceof Uint8Array) {
                                        ingestArrayBufferJsonSafe(bufItem.buffer.slice(bufItem.byteOffset, bufItem.byteOffset + bufItem.byteLength));
                                    } else if (bufItem instanceof ArrayBuffer) {
                                        ingestArrayBufferJsonSafe(bufItem);
                                    }
                                }
                            }
                        } catch (_) {}
                        return cb.call(this, eventParam);
                    };
                    return origCreateHandler(wrappedCb);
                }
                return origCreateHandler(cb);
            };
            try { lib.__vvWrapped = true; } catch (_) {}
        }
        return lib;
    }

    if (window.IrisCore) {
        wrapIrisCoreLib(window.IrisCore);
    } else {
        try {
            let irisCoreValue = undefined;
            Object.defineProperty(window, 'IrisCore', {
                configurable: true,
                enumerable: true,
                get: () => irisCoreValue,
                set: (v) => {
                    irisCoreValue = wrapIrisCoreLib(v);
                }
            });
        } catch (_) {}
    }

    function syncAgoraIrisMappings() {
        if (window.IrisCore) {
            wrapIrisCoreLib(window.IrisCore);
        }
        const managers = [];
        try {
            if (window.__AGORA_IRIS_CLIENT_MANAGER__) {
                managers.push(window.__AGORA_IRIS_CLIENT_MANAGER__);
            }
            const engines = window.__AGORA_IRIS_API_ENGINE_LIST__;
            if (Array.isArray(engines)) {
                for (const eng of engines) {
                    const interceptors = eng && eng.apiInterceptors;
                    if (!Array.isArray(interceptors)) continue;
                    for (const ic of interceptors) {
                        if (ic && ic.irisClientManager && !managers.includes(ic.irisClientManager)) {
                            managers.push(ic.irisClientManager);
                        }
                    }
                }
            }
        } catch (_) {}

        for (const mgr of managers) {
            try {
                if (Array.isArray(mgr.userInfoList)) {
                    for (const ui of mgr.userInfoList) {
                        if (!ui || ui.uid === undefined || ui.uid === null || !ui.userAccount) continue;
                        linkUserAliases([
                            ...expandIdVariants(String(ui.uid).trim()),
                            ...expandIdVariants(String(ui.userAccount).trim())
                        ]);
                    }
                }

                const clients = mgr && mgr.irisClientList;
                if (!Array.isArray(clients)) continue;
                for (const client of clients) {
                    const rtc = client && client.agoraRTCClient;
                    const chId = (client && client.connection && client.connection.channelId) || (rtc && rtc.channelName) || '';
                    if (chId) {
                        activeAgoraChannelId = String(chId);
                    }
                    if (!rtc) continue;
                    const remotes = Array.isArray(rtc.remoteUsers) ? rtc.remoteUsers : [];
                    if (rtc.connectionState === 'CONNECTED' || remotes.length > 0) {
                        activeSdkSessionCount++;
                    }
                    for (const u of remotes) {
                        if (!u || u.uid === undefined || u.uid === null || u.hasAudio === false) continue;
                        const at = u.audioTrack;
                        if (!at) continue;
                        const uidStr = String(u.uid).trim();
                        if (!uidStr || uidStr === '0') continue;
                        if (u._uintid !== undefined && u._uintid !== null) {
                            const uintStr = String(u._uintid).trim();
                            if (uintStr && uintStr !== '0' && uintStr !== uidStr) {
                                linkUserAliases([...expandIdVariants(uidStr), ...expandIdVariants(uintStr)]);
                            }
                        }

                        let invokedTrack = null;
                        if (typeof at.getMediaStreamTrack === 'function') {
                            try { invokedTrack = at.getMediaStreamTrack(true); } catch (_) {}
                        }
                        const candidates = [
                            at._originMediaStreamTrack,
                            at._rtpTransceiver && at._rtpTransceiver.receiver && at._rtpTransceiver.receiver.track,
                            at.mediaStreamTrack,
                            at._mediaStreamTrack,
                            invokedTrack,
                            at._lowRtpTransceiver && at._lowRtpTransceiver.receiver && at._lowRtpTransceiver.receiver.track
                        ];

                        let primaryTrack = null;
                        let anyCapturedForUser = false;
                        for (const mst of candidates) {
                            if (!isLiveRemoteAudioTrack(mst)) continue;
                            recordTrackUid(mst, uidStr);
                            activeSdkRemoteTrackIds.add(mst.id);
                            if (!primaryTrack) primaryTrack = mst;
                            if (capturedTracks.has(mst.id)) anyCapturedForUser = true;
                        }

                        if (primaryTrack) {
                            sdkUidPrimaryTrackId.set(uidStr, primaryTrack.id);
                            if (!anyCapturedForUser) {
                                attachRemoteAudioTrack(primaryTrack, null, true);
                            }
                        }
                    }
                }
            } catch (_) {}
        }
    }

    function syncTrtcMappings() {
        if (window.TRTC) {
            wrapTrtcLib(window.TRTC);
        }
        for (const client of trackedTrtcClients) {
            try {
                const room = client && client._room;
                if (!room) continue;
                activeSdkSessionCount++;
                const remoteMap = room.remotePublishedUserMap;
                if (!remoteMap || typeof remoteMap.forEach !== 'function') continue;
                remoteMap.forEach((entry, userId) => {
                    const uidStr = String(userId).trim();
                    if (!uidStr || uidStr === '0') return;
                    const rt = entry && entry.remoteAudioTrack;
                    let getAudioResult = null;
                    if (typeof client.getAudioTrack === 'function') {
                        try { getAudioResult = client.getAudioTrack({ userId: userId }); } catch (_) {}
                    }
                    let rtGetterResult = null;
                    if (rt && typeof rt.getMediaStreamTrack === 'function') {
                        try { rtGetterResult = rt.getMediaStreamTrack(); } catch (_) {}
                    }
                    const candidates = [
                        rt && rt.mediaTrack,
                        rt && rt._mediaTrack,
                        rt && rt.mediaStreamTrack,
                        rtGetterResult,
                        getAudioResult
                    ];

                    let primaryTrack = null;
                    let anyCapturedForUser = false;
                    for (const mst of candidates) {
                        if (!isLiveRemoteAudioTrack(mst)) continue;
                        recordTrackUid(mst, uidStr);
                        activeSdkRemoteTrackIds.add(mst.id);
                        if (!primaryTrack) primaryTrack = mst;
                        if (capturedTracks.has(mst.id)) anyCapturedForUser = true;
                    }

                    if (primaryTrack) {
                        sdkUidPrimaryTrackId.set(uidStr, primaryTrack.id);
                        if (!anyCapturedForUser) {
                            attachRemoteAudioTrack(primaryTrack, null, true);
                        }
                    }
                });
            } catch (_) {}
        }
    }

    function syncSdkTrackUidMappings() {
        activeSdkSessionCount = 0;
        activeSdkRemoteTrackIds.clear();
        sdkUidPrimaryTrackId.clear();
        syncAgoraIrisMappings();
        syncTrtcMappings();
    }

    function cleanupTrack(trackId) {
        const rec = capturedTracks.get(trackId);
        if (!rec) return;
        capturedTracks.delete(trackId);
        slotToTrack.delete(rec.slot);
        try {
            if (rec.workletNode) {
                rec.workletNode.port.postMessage({ cmd: 'stop' });
                rec.workletNode.disconnect();
            }
            if (rec.scriptNode) {
                rec.scriptNode.onaudioprocess = null;
                rec.scriptNode.disconnect();
            }
            if (rec.sourceNode) {
                rec.sourceNode.disconnect();
            }
        } catch (_) {}
        pushDomState(true);
    }

    function attachRemoteAudioTrack(track, stream, skipStatePush = false) {
        if (!track || track.kind !== 'audio' || track.readyState === 'ended' || isLocalSenderTrack(track.id)) return;
        const existing = capturedTracks.get(track.id);
        if (existing) {
            if (stream && !existing.streamId) {
                existing.streamId = stream.id || '';
            }
            return;
        }

        const slot = nextTrackSlot++;
        if (nextTrackSlot > 65000) nextTrackSlot = 1;

        const record = {
            slot: slot,
            trackId: track.id,
            streamId: stream ? (stream.id || '') : '',
            track: track,
            sampleRate: 48000,
            rms: 0,
            lastActiveAt: 0,
            suppressed: false,
            sourceNode: null,
            workletNode: null,
            scriptNode: null
        };

        capturedTracks.set(track.id, record);
        slotToTrack.set(slot, record);

        track.addEventListener('ended', () => cleanupTrack(track.id), { once: true });
        track.addEventListener('mute', () => pushDomState(false));
        track.addEventListener('unmute', () => pushDomState(false));

        const ctx = getOrCreateAudioContext();
        if (ctx) {
            record.sampleRate = ctx.sampleRate || 48000;
            const isolatedStream = new MediaStream([track]);
            try {
                const source = ctx.createMediaStreamSource(isolatedStream);
                record.sourceNode = source;

                ensureWorkletLoaded(ctx).then((ok) => {
                    if (!capturedTracks.has(track.id)) return;
                    if (ok && typeof AudioWorkletNode !== 'undefined') {
                        try {
                            const node = new AudioWorkletNode(ctx, 'vv-pcm-extractor', {
                                numberOfInputs: 1,
                                numberOfOutputs: 1,
                                channelCount: 1,
                                channelCountMode: 'explicit',
                                processorOptions: { trackSlot: slot }
                            });
                            node.port.onmessage = (ev) => {
                                const d = ev.data;
                                if (!d || !d.samples) return;
                                record.sampleRate = d.sr || record.sampleRate;
                                record.rms = d.rms || 0;
                                if (record.rms > 0.008) {
                                    record.lastActiveAt = Date.now();
                                }
                                sendAudioFrameBinary(slot, record.sampleRate, new Float32Array(d.samples));
                            };
                            source.connect(node);
                            if (silentSinkGain) node.connect(silentSinkGain);
                            record.workletNode = node;
                            return;
                        } catch (_) {
                            // Fall through to ScriptProcessorNode fallback.
                        }
                    }

                    if (typeof ctx.createScriptProcessor === 'function') {
                        const sp = ctx.createScriptProcessor(512, 1, 1);
                        sp.onaudioprocess = (e) => {
                            const inputBuf = e.inputBuffer.getChannelData(0);
                            let sumSq = 0;
                            for (let i = 0; i < inputBuf.length; i++) {
                                sumSq += inputBuf[i] * inputBuf[i];
                            }
                            record.rms = Math.sqrt(sumSq / Math.max(1, inputBuf.length));
                            if (record.rms > 0.008) {
                                record.lastActiveAt = Date.now();
                            }
                            record.sampleRate = ctx.sampleRate || 48000;
                            sendAudioFrameBinary(slot, record.sampleRate, new Float32Array(inputBuf));
                        };
                        source.connect(sp);
                        if (silentSinkGain) sp.connect(silentSinkGain);
                        record.scriptNode = sp;
                    }
                });
            } catch (_) {
                // Ignore if MediaStreamSource fails temporarily.
            }
        }

        syncAllMediaElementsMuteState();
        if (!skipStatePush) {
            syncSdkTrackUidMappings();
            pushDomState(true);
        }
    }

    function parseSdpForHints(desc) {
        if (!desc || typeof desc.sdp !== 'string') return;
        const lines = desc.sdp.split(/\r?\n/);
        let currentMsid = '';
        for (const line of lines) {
            if (line.startsWith('a=msid:')) {
                currentMsid = line.slice(7).trim();
                const parts = currentMsid.split(/\s+/);
                if (parts.length >= 2) {
                    sdpTrackHints.set(parts[1], parts[0]);
                }
            } else if (line.startsWith('a=ssrc:') && line.includes('msid:')) {
                const m = line.match(/msid:([^\s]+)\s+([^\s]+)/);
                if (m) {
                    sdpTrackHints.set(m[2], m[1]);
                }
            } else if (line.startsWith('a=ssrc:') && line.includes('cname:')) {
                const m = line.match(/cname:([^\s]+)/);
                if (m && currentMsid) {
                    const parts = currentMsid.split(/\s+/);
                    if (parts[1]) {
                        sdpTrackHints.set(parts[1] + ':cname', m[1]);
                    }
                }
            }
        }
    }

    function scanPeerConnectionReceivers(pc) {
        if (!pc) return;
        try {
            if (typeof pc.getTransceivers === 'function') {
                const transceivers = pc.getTransceivers();
                for (const tr of transceivers) {
                    const track = tr && tr.receiver && tr.receiver.track;
                    if (!track || track.kind !== 'audio') continue;
                    if (isTransceiverReceivingAudio(tr) && !isLocalSenderTrack(track.id)) {
                        attachRemoteAudioTrack(track, null, true);
                    } else if (capturedTracks.has(track.id)) {
                        cleanupTrack(track.id);
                    }
                }
                return;
            }
            if (typeof pc.getReceivers === 'function') {
                const receivers = pc.getReceivers();
                for (const r of receivers) {
                    if (r && r.track && r.track.kind === 'audio' && r.track.readyState !== 'ended' && !isLocalSenderTrack(r.track.id)) {
                        attachRemoteAudioTrack(r.track, null, true);
                    }
                }
            }
        } catch (_) {}
    }

    function removePeerConnection(pc) {
        peerConnections.delete(pc);
        try {
            if (typeof pc.getReceivers === 'function') {
                for (const r of pc.getReceivers()) {
                    if (r && r.track) cleanupTrack(r.track.id);
                }
            }
        } catch (_) {}
        pushDomState(true);
    }

    function ensurePeerConnectionHooked(pc) {
        if (!pc || hookedPeerConnections.has(pc)) return;
        hookedPeerConnections.add(pc);
        peerConnections.add(pc);

        try {
            pc.addEventListener('track', (ev) => {
                if (!ev || !ev.track || ev.track.kind !== 'audio') return;
                if (ev.transceiver && (ev.transceiver.stopped || ev.transceiver.currentDirection === 'sendonly' || ev.transceiver.currentDirection === 'inactive')) {
                    return;
                }
                if (isLocalSenderTrack(ev.track.id)) return;
                const stream = (ev.streams && ev.streams[0]) || null;
                attachRemoteAudioTrack(ev.track, stream);
            });

            const onConnChange = () => {
                if (pc.connectionState === 'closed' || pc.connectionState === 'failed' || pc.iceConnectionState === 'closed') {
                    removePeerConnection(pc);
                } else {
                    scanPeerConnectionReceivers(pc);
                    pushDomState(false);
                }
            };
            pc.addEventListener('connectionstatechange', onConnChange);
            pc.addEventListener('iceconnectionstatechange', onConnChange);
            scanPeerConnectionReceivers(pc);
            pushDomState(true);
        } catch (_) {}
    }

    function hasActiveVoicePeerConnection() {
        for (const pc of Array.from(peerConnections)) {
            const cs = pc.connectionState;
            const ics = pc.iceConnectionState;
            if (cs === 'closed' || cs === 'failed' || ics === 'closed') {
                removePeerConnection(pc);
                continue;
            }
            if (cs === 'connected' || cs === 'connecting' ||
                ics === 'connected' || ics === 'completed') {
                return true;
            }
        }
        return false;
    }

    const NativeRTCPeerConnection = window.RTCPeerConnection || window.webkitRTCPeerConnection;
    if (NativeRTCPeerConnection) {
        const proto = NativeRTCPeerConnection.prototype;
        if (proto) {
            const origSetRemote = proto.setRemoteDescription;
            if (typeof origSetRemote === 'function') {
                proto.setRemoteDescription = function (desc, ...rest) {
                    ensurePeerConnectionHooked(this);
                    parseSdpForHints(desc);
                    const p = origSetRemote.call(this, desc, ...rest);
                    if (p && typeof p.then === 'function') {
                        p.then(() => {
                            scanPeerConnectionReceivers(this);
                            syncAllMediaElementsMuteState();
                            pushDomState(true);
                        }).catch(() => {});
                    }
                    return p;
                };
            }

            const origSetLocal = proto.setLocalDescription;
            if (typeof origSetLocal === 'function') {
                proto.setLocalDescription = function (...args) {
                    ensurePeerConnectionHooked(this);
                    return origSetLocal.apply(this, args);
                };
            }

            const origAddTrack = proto.addTrack;
            if (typeof origAddTrack === 'function') {
                proto.addTrack = function (...args) {
                    ensurePeerConnectionHooked(this);
                    return origAddTrack.apply(this, args);
                };
            }

            const origAddTransceiver = proto.addTransceiver;
            if (typeof origAddTransceiver === 'function') {
                proto.addTransceiver = function (...args) {
                    ensurePeerConnectionHooked(this);
                    return origAddTransceiver.apply(this, args);
                };
            }

            const origClose = proto.close;
            if (typeof origClose === 'function') {
                proto.close = function (...args) {
                    const res = origClose.apply(this, args);
                    removePeerConnection(this);
                    return res;
                };
            }
        }

        const WrappedRTCPeerConnection = function (config, constraints) {
            const pc = constraints !== undefined
                ? new NativeRTCPeerConnection(config, constraints)
                : new NativeRTCPeerConnection(config);
            ensurePeerConnectionHooked(pc);
            return pc;
        };

        WrappedRTCPeerConnection.prototype = NativeRTCPeerConnection.prototype;
        try {
            Object.setPrototypeOf(WrappedRTCPeerConnection, NativeRTCPeerConnection);
        } catch (_) {}

        if (window.RTCPeerConnection) window.RTCPeerConnection = WrappedRTCPeerConnection;
        if (window.webkitRTCPeerConnection) window.webkitRTCPeerConnection = WrappedRTCPeerConnection;
    }

    ['pointerdown', 'keydown', 'click'].forEach((evt) => {
        window.addEventListener(evt, () => {
            if (sharedAudioCtx && sharedAudioCtx.state === 'suspended') {
                sharedAudioCtx.resume().catch(() => {});
            }
        }, { capture: true, passive: true });
    });

    // =========================================================================
    // 4. <audio> + Web Audio (createMediaStreamSource) Mute Control w/ Auto-Restore
    // =========================================================================
    const managedMediaState = new WeakMap();
    const trackedAudioElements = new Set();
    const managedWebAudioGains = new Set(); // { gainNode, stream }

    function isRemoteAudioStream(stream) {
        if (!stream || typeof stream.getAudioTracks !== 'function') return false;
        const tracks = stream.getAudioTracks();
        for (const t of tracks) {
            if (capturedTracks.has(t.id)) return true;
        }
        for (const pc of peerConnections) {
            try {
                for (const r of pc.getReceivers()) {
                    if (r.track && tracks.includes(r.track)) {
                        attachRemoteAudioTrack(r.track, stream);
                        return true;
                    }
                }
            } catch (_) {}
        }
        return false;
    }

    function applyMuteToElement(el) {
        if (!el || el.tagName !== 'AUDIO') return;
        trackedAudioElements.add(el);

        const remoteCaptured = isRemoteAudioStream(el.srcObject);
        const shouldMute = remoteCaptured && isBridgeAudioActive();
        let st = managedMediaState.get(el);

        if (shouldMute) {
            if (!st) {
                st = { origMuted: el.muted, weMuted: false };
                managedMediaState.set(el, st);
            }
            if (!st.weMuted) {
                st.origMuted = el.muted;
                st.weMuted = true;
            }
            if (!el.muted) {
                el.muted = true;
            }
        } else if (st && st.weMuted) {
            el.muted = st.origMuted;
            st.weMuted = false;
        }
    }

    function syncManagedWebAudioGains() {
        const active = isBridgeAudioActive();
        for (const entry of Array.from(managedWebAudioGains)) {
            if (!entry || !entry.gainNode) {
                managedWebAudioGains.delete(entry);
                continue;
            }
            const shouldMute = active && isRemoteAudioStream(entry.stream);
            try {
                const targetVal = shouldMute ? 0.0 : 1.0;
                if (entry.gainNode.gain.value !== targetVal) {
                    entry.gainNode.gain.value = targetVal;
                }
            } catch (_) {}
        }
    }

    function syncAllMediaElementsMuteState() {
        for (const el of Array.from(trackedAudioElements)) {
            if (!el.isConnected && !el.srcObject) {
                trackedAudioElements.delete(el);
                continue;
            }
            applyMuteToElement(el);
        }
        if (document) {
            const audios = document.querySelectorAll('audio');
            for (const el of audios) {
                applyMuteToElement(el);
            }
        }
        syncManagedWebAudioGains();
    }

    // Hook AudioContext.createMediaStreamSource (used by TRTC / Agora Web Audio playback)
    function patchAudioContextProto(Ctx) {
        if (!Ctx || !Ctx.prototype || typeof Ctx.prototype.createMediaStreamSource !== 'function') return;
        const origCreateSource = Ctx.prototype.createMediaStreamSource;
        Ctx.prototype.createMediaStreamSource = function (stream) {
            const srcNode = origCreateSource.call(this, stream);
            if (this.__vvInternalAudioCtx) {
                return srcNode;
            }

            if (isRemoteAudioStream(stream) && typeof this.createGain === 'function') {
                try {
                    const muteGain = this.createGain();
                    muteGain.gain.value = isBridgeAudioActive() ? 0.0 : 1.0;
                    origCreateSource; // keep reference
                    const origConnect = srcNode.connect.bind(srcNode);
                    const origDisconnect = srcNode.disconnect ? srcNode.disconnect.bind(srcNode) : null;
                    origConnect(muteGain);
                    managedWebAudioGains.add({ gainNode: muteGain, stream: stream });

                    srcNode.connect = function (dest, ...rest) {
                        return muteGain.connect(dest, ...rest);
                    };
                    if (origDisconnect) {
                        srcNode.disconnect = function (...args) {
                            try { muteGain.disconnect(...args); } catch (_) {}
                        };
                    }
                } catch (_) {}
            }
            return srcNode;
        };
    }

    patchAudioContextProto(window.AudioContext);
    if (window.webkitAudioContext && window.webkitAudioContext !== window.AudioContext) {
        patchAudioContextProto(window.webkitAudioContext);
    }

    try {
        const srcDesc = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'srcObject');
        if (srcDesc && typeof srcDesc.set === 'function') {
            Object.defineProperty(HTMLMediaElement.prototype, 'srcObject', {
                configurable: true,
                enumerable: srcDesc.enumerable,
                get: srcDesc.get,
                set: function (val) {
                    srcDesc.set.call(this, val);
                    if (this.tagName === 'AUDIO') {
                        applyMuteToElement(this);
                    }
                }
            });
        }
    } catch (_) {}

    const origPlay = HTMLMediaElement.prototype.play;
    if (typeof origPlay === 'function') {
        HTMLMediaElement.prototype.play = function (...args) {
            if (this.tagName === 'AUDIO') {
                applyMuteToElement(this);
            }
            return origPlay.apply(this, args);
        };
    }

    const domObserver = new MutationObserver(() => {
        syncAllMediaElementsMuteState();
    });

    function startDomObserver() {
        const target = document.documentElement || document.body;
        if (target) {
            domObserver.observe(target, { childList: true, subtree: true });
        }
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', startDomObserver, { once: true });
    } else {
        startDomObserver();
    }

    // =========================================================================
    // 5. Passive User Directory Sniffer (XHR / Fetch / WebSocket / IndexedDB)
    // =========================================================================
    const networkUserDirectory = new Map(); // id string -> { id, name, avatarUrl, updatedAt }
    const userIdAliases = new Map();        // id string -> Set<id string>
    const IGNORED_ENUM_NAMES = new Set([
        'ENABLED', 'DISABLED', 'DELETED', 'PERSON', 'NORMAL',
        'SERVICE', 'ROBOT', 'VIP', 'ONLINE', 'OFFLINE', 'RTC', 'UNKNOWN', 'DEFAULT'
    ]);

    function linkUserAliases(ids) {
        if (!ids || ids.length < 2) return;
        const merged = new Set();
        for (const id of ids) {
            merged.add(id);
            const existing = userIdAliases.get(id);
            if (existing) {
                for (const alias of existing) {
                    if (merged.size >= 16) break;
                    merged.add(alias);
                }
            }
        }
        for (const id of merged) {
            userIdAliases.set(id, merged);
        }
        if (userIdAliases.size > 3000) {
            const firstKey = userIdAliases.keys().next().value;
            if (firstKey !== undefined) userIdAliases.delete(firstKey);
        }
    }

    function normalizeAvatarCandidate(raw) {
        if (typeof raw !== 'string') return '';
        let s = raw.trim();
        if (!s) return '';
        if (s.startsWith('//')) s = 'https:' + s;
        if (/^(https?:\/\/|data:image\/)/i.test(s)) {
            return s;
        }
        return '';
    }

    function normalizeNameCandidate(raw) {
        if (typeof raw !== 'string') return '';
        const s = raw.trim();
        if (s.length < 1 || s.length > 48) return '';
        if (/^https?:/i.test(s) || IGNORED_ENUM_NAMES.has(s)) return '';
        return s;
    }

    function isNumericId(s) {
        return typeof s === 'string' && /^\d{4,12}$/.test(s);
    }

    function isHexUid(s) {
        return typeof s === 'string' && /^[0-9a-f]{24,40}$/i.test(s);
    }

    function expandIdVariants(idStr) {
        const variants = [idStr];
        if (/^\d+$/.test(idStr)) {
            const stripped = idStr.replace(/^0+/, '');
            if (stripped.length >= 2 && !variants.includes(stripped)) {
                variants.push(stripped);
            }
            if (stripped.length >= 2 && stripped.length <= 9) {
                const padded9 = stripped.padStart(9, '0');
                if (!variants.includes(padded9)) {
                    variants.push(padded9);
                }
            }
        }
        return variants;
    }

    function upsertNetworkUserEntry(idStr, nameStr, avatarStr, preserveExistingName = false) {
        const now = Date.now();
        const prev = networkUserDirectory.get(idStr);
        const mergedName = preserveExistingName
            ? ((prev && prev.name) || nameStr)
            : (nameStr || (prev ? prev.name : ''));
        const mergedAvatar = avatarStr || (prev ? prev.avatarUrl : '');
        if (!mergedName && !mergedAvatar) return;

        networkUserDirectory.set(idStr, {
            id: idStr,
            name: mergedName,
            avatarUrl: mergedAvatar,
            updatedAt: now
        });
        if (networkUserDirectory.size > 3000) {
            const firstKey = networkUserDirectory.keys().next().value;
            if (firstKey !== undefined) networkUserDirectory.delete(firstKey);
        }
    }

    function recordNetworkUserCandidate(obj, parentKey) {
        if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return;

        const hasContainerKeys = ('roomId' in obj || 'areaName' in obj || 'roomName' in obj || 'channelName' in obj || 'guild_id' in obj);
        const hasSpecificUserKeys = ('uid' in obj || 'cid' in obj || 'userAccount' in obj || 'userCommonId' in obj || 'commonId' in obj || 'person' in obj || 'personRole' in obj || 'personType' in obj || 'rtcUid' in obj || 'nickname' in obj || 'username' in obj);
        if (hasContainerKeys && !hasSpecificUserKeys) return;

        const rawIdFields = [
            obj.userCommonId, obj.commonId, obj.rtcUid, obj.uid,
            obj.userId, obj.person, obj.personId, obj.memberId, obj.pid, obj.id,
            obj.cid, obj.userAccount, obj.uniqueId
        ];
        if (typeof parentKey === 'string' && (isNumericId(parentKey) || isHexUid(parentKey))) {
            rawIdFields.push(parentKey);
        }

        const ids = [];
        for (const rawId of rawIdFields) {
            if (rawId === undefined || rawId === null) continue;
            const idStr = String(rawId).trim();
            if (idStr.length >= 2 && idStr.length <= 64 && idStr !== '0' && idStr !== 'null' && idStr !== 'undefined') {
                for (const variant of expandIdVariants(idStr)) {
                    if (!ids.includes(variant)) {
                        ids.push(variant);
                    }
                }
            }
        }
        if (ids.length === 0) return;

        const nameStr = normalizeNameCandidate(
            obj.nickname ?? obj.nickName ?? obj.nick ?? obj.displayName ?? obj.username ?? obj.userName ?? obj.personName ?? obj.remarkName ?? obj.name
        );
        const avatarStr = normalizeAvatarCandidate(
            obj.avatar ?? obj.avatarUrl ?? obj.headUrl ?? obj.headImg ?? obj.headImage ?? obj.portrait ?? obj.faceUrl ?? obj.avatarURL
        );

        linkUserAliases(ids);
        if (!nameStr && !avatarStr) return;

        for (const idStr of ids) {
            upsertNetworkUserEntry(idStr, nameStr, avatarStr, false);
        }
    }

    function walkJsonForUsers(node, depth, parentKey) {
        if (!node || typeof node !== 'object' || depth > 10) return;
        if (Array.isArray(node)) {
            const limit = Math.min(node.length, 300);
            for (let i = 0; i < limit; i++) {
                walkJsonForUsers(node[i], depth + 1, '');
            }
            return;
        }
        recordNetworkUserCandidate(node, parentKey);
        const keys = Object.keys(node);
        const keyLimit = Math.min(keys.length, 400);
        for (let i = 0; i < keyLimit; i++) {
            const k = keys[i];
            const val = node[k];
            if (typeof val === 'string') {
                if (depth < 8 && val.length >= 2 && val.length <= 768 * 1024 && (val[0] === '{' || val[0] === '[')) {
                    ingestJsonTextSafe(val, depth + 1);
                } else if ((isNumericId(k) && isHexUid(val)) || (isHexUid(k) && isNumericId(val))) {
                    linkUserAliases([...expandIdVariants(k), ...expandIdVariants(val)]);
                } else if (isHexUid(k) && !isHexUid(val) && !isNumericId(val)) {
                    const nick = normalizeNameCandidate(val);
                    if (nick) {
                        upsertNetworkUserEntry(k, nick, '', true);
                    }
                }
            } else if (val && typeof val === 'object') {
                walkJsonForUsers(val, depth + 1, k);
            }
        }
    }

    function ingestJsonTextSafe(text, depth = 0) {
        if (depth > 8 || typeof text !== 'string' || text.length < 2 || text.length > 768 * 1024) return;
        const t = text.trim();
        if (!(t.startsWith('{') || t.startsWith('['))) return;
        try {
            walkJsonForUsers(JSON.parse(t), depth, '');
        } catch (_) {}
    }

    const utf8Decoder = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8') : null;
    let oopzSelfUid = '';
    let oopzEnteredChannelId = '';
    const oopzChannelMembers = new Map(); // channelId string -> Set<uid string>
    let fetchApiHits = 0;
    let fetchJsonHits = 0;

    function normalizeOopzChannelId(ch) {
        if (typeof ch !== 'string' && typeof ch !== 'number') return '';
        let s = String(ch).trim();
        if (!s) return '';
        s = s.replace(/_[a-z]$/i, '');
        return s;
    }

    function scheduleQuickStatePush() {
        if (!capturedTracks || capturedTracks.size === 0) return;
        try {
            window.setTimeout(() => pushDomState(false), 20);
        } catch (_) {}
    }

    function addChannelMemberUid(channelId, uid) {
        if (!channelId || !uid) return;
        const ch = normalizeOopzChannelId(channelId);
        const u = String(uid).trim();
        if (ch.length < 4 || !isHexUid(u)) return;
        let set = oopzChannelMembers.get(ch);
        if (!set) {
            set = new Set();
            oopzChannelMembers.set(ch, set);
            if (oopzChannelMembers.size > 120) {
                const firstKey = oopzChannelMembers.keys().next().value;
                if (firstKey !== undefined) oopzChannelMembers.delete(firstKey);
            }
        }
        set.add(u);
    }

    function walkChannelMembersContainer(node, depth, currentChannelId) {
        if (!node || typeof node !== 'object' || depth > 5) return;
        if (Array.isArray(node)) {
            for (let i = 0; i < Math.min(node.length, 300); i++) {
                const item = node[i];
                if (typeof item === 'string' && isHexUid(item) && currentChannelId) {
                    addChannelMemberUid(currentChannelId, item);
                } else if (item && typeof item === 'object') {
                    walkChannelMembersContainer(item, depth + 1, currentChannelId);
                }
            }
            return;
        }

        const ownCh = node.channelId ?? node.channel ?? (typeof node.id === 'string' && node.id.length >= 6 && !isHexUid(node.id) ? node.id : null);
        const chContext = (ownCh && typeof ownCh === 'string') ? normalizeOopzChannelId(ownCh) : currentChannelId;
        const memberUid = node.uid ?? node.person ?? node.userId;
        if (chContext && typeof memberUid === 'string' && isHexUid(memberUid)) {
            addChannelMemberUid(chContext, memberUid);
        }

        const keys = Object.keys(node);
        for (let i = 0; i < Math.min(keys.length, 300); i++) {
            const k = keys[i];
            const val = node[k];
            if (!val || typeof val !== 'object') continue;
            const nextCh = (Array.isArray(val) && k.length >= 6 && !/^(members|memberList|voiceMembers|persons|users|channels|groups|data|list)$/i.test(k))
                ? normalizeOopzChannelId(k)
                : chContext;
            walkChannelMembersContainer(val, depth + 1, nextCh);
        }
    }

    function extractChannelMembersFromApi(url, parsed) {
        if (!parsed || typeof parsed !== 'object') return;
        const u = (url || '').toLowerCase();
        try {
            if (u.includes('persondetail') && parsed.data && isHexUid(parsed.data.uid)) {
                oopzSelfUid = parsed.data.uid;
            }
            if (u.includes('channel/enter') && parsed.data && typeof parsed.data === 'object') {
                const ch = normalizeOopzChannelId(parsed.data.channelId ?? parsed.data.channel);
                if (ch.length >= 4) {
                    oopzEnteredChannelId = ch;
                }
            }
            if (u.includes('membersbychannels') || u.includes('detail/v1/channels')) {
                walkChannelMembersContainer(parsed.data || parsed, 0, '');
            }
        } catch (_) {}
    }

    function ingestApiParsedObject(url, parsed) {
        if (!parsed || typeof parsed !== 'object') return;
        const prevDir = networkUserDirectory.size;
        const prevChCount = oopzChannelMembers.size;
        fetchJsonHits++;
        walkJsonForUsers(parsed, 0, '');
        extractChannelMembersFromApi(url, parsed);
        if (networkUserDirectory.size !== prevDir || oopzChannelMembers.size !== prevChCount) {
            scheduleQuickStatePush();
        }
    }

    function ingestApiResponseText(url, text) {
        if (typeof text !== 'string' || text.length < 2 || text.length > 1024 * 1024) return;
        const t = text.trim();
        if (!(t.startsWith('{') || t.startsWith('['))) return;
        try {
            const parsed = JSON.parse(t);
            ingestApiParsedObject(url, parsed);
        } catch (_) {}
    }

    function ingestApiResponseBuffer(url, buf) {
        if (!utf8Decoder || !(buf instanceof ArrayBuffer) || buf.byteLength < 2 || buf.byteLength > 1024 * 1024) return;
        try {
            const bytes = new Uint8Array(buf, 0, Math.min(buf.byteLength, 32));
            let i = 0;
            while (i < bytes.length && i < 16) {
                const b = bytes[i];
                if (b === 0x20 || b === 0x09 || b === 0x0A || b === 0x0D) {
                    i++;
                    continue;
                }
                break;
            }
            if (i >= bytes.length || (bytes[i] !== 0x7B && bytes[i] !== 0x5B)) return;
            const decoded = utf8Decoder.decode(new Uint8Array(buf));
            ingestApiResponseText(url, decoded);
        } catch (_) {}
    }

    function ingestArrayBufferJsonSafe(buf) {
        if (!utf8Decoder || !(buf instanceof ArrayBuffer) || buf.byteLength < 2 || buf.byteLength > 1024 * 1024) return;
        try {
            const bytes = new Uint8Array(buf, 0, Math.min(buf.byteLength, 32));
            let i = 0;
            while (i < bytes.length && i < 16) {
                const b = bytes[i];
                if (b === 0x20 || b === 0x09 || b === 0x0A || b === 0x0D) {
                    i++;
                    continue;
                }
                break;
            }
            if (i >= bytes.length || (bytes[i] !== 0x7B && bytes[i] !== 0x5B)) return;
            const decoded = utf8Decoder.decode(new Uint8Array(buf));
            ingestJsonTextSafe(decoded);
        } catch (_) {}
    }

    function decodeRequestBodyText(body) {
        if (!body) return '';
        if (typeof body === 'string') return body;
        if (utf8Decoder) {
            try {
                if (body instanceof ArrayBuffer) return utf8Decoder.decode(new Uint8Array(body));
                if (ArrayBuffer.isView(body)) {
                    return utf8Decoder.decode(new Uint8Array(body.buffer, body.byteOffset, body.byteLength));
                }
            } catch (_) {}
        }
        return '';
    }

    function tapFetchResponse(finalUrl, resp) {
        try {
            if (!resp || !resp.ok) return;
            if (/\.(wasm|png|jpe?g|webp|gif|svg|ico|mp3|wav|ogg|ttf|woff2?|m?js|css|html)(\?|$)/i.test(finalUrl)) {
                return;
            }
            const ct = ((resp.headers && resp.headers.get && resp.headers.get('content-type')) || '').toLowerCase();
            if (ct.includes('image/') || ct.includes('audio/') || ct.includes('video/') ||
                ct.includes('font/') || ct.includes('wasm') ||
                ct.includes('javascript') || ct.includes('css') || ct.includes('html')) {
                return;
            }

            fetchApiHits++;
            let tapped = false;
            let bodyTapped = false;

            const body = resp.body;
            if (body && typeof body.getReader === 'function') {
                try {
                    const origGetReader = body.getReader.bind(body);
                    Object.defineProperty(body, 'getReader', {
                        configurable: true,
                        value: function (...readerArgs) {
                            const reader = origGetReader(...readerArgs);
                            if (reader && typeof reader.read === 'function') {
                                const origRead = reader.read.bind(reader);
                                const chunks = [];
                                let totalBytes = 0;
                                reader.read = function () {
                                    return origRead().then((res) => {
                                        try {
                                            if (res && res.value && totalBytes < 1024 * 1024) {
                                                const copy = res.value instanceof Uint8Array
                                                    ? res.value.slice()
                                                    : new Uint8Array(res.value);
                                                chunks.push(copy);
                                                totalBytes += copy.byteLength;
                                            }
                                            if (res && res.done && !tapped && totalBytes > 0) {
                                                tapped = true;
                                                const merged = new Uint8Array(totalBytes);
                                                let offset = 0;
                                                for (const c of chunks) {
                                                    merged.set(c, offset);
                                                    offset += c.byteLength;
                                                }
                                                ingestApiResponseBuffer(finalUrl, merged.buffer);
                                            }
                                        } catch (_) {}
                                        return res;
                                    });
                                };
                            }
                            return reader;
                        }
                    });
                    bodyTapped = true;
                } catch (_) {
                    bodyTapped = false;
                }
            }

            try {
                if (typeof resp.text === 'function') {
                    const origText = resp.text.bind(resp);
                    resp.text = function () {
                        return origText().then((txt) => {
                            if (!tapped) {
                                tapped = true;
                                try { ingestApiResponseText(finalUrl, txt); } catch (_) {}
                            }
                            return txt;
                        });
                    };
                }
                if (typeof resp.json === 'function') {
                    const origJson = resp.json.bind(resp);
                    resp.json = function () {
                        return origJson().then((obj) => {
                            if (!tapped) {
                                tapped = true;
                                try { ingestApiParsedObject(finalUrl, obj); } catch (_) {}
                            }
                            return obj;
                        });
                    };
                }
                if (typeof resp.arrayBuffer === 'function') {
                    const origAb = resp.arrayBuffer.bind(resp);
                    resp.arrayBuffer = function () {
                        return origAb().then((buf) => {
                            if (!tapped) {
                                tapped = true;
                                try { ingestApiResponseBuffer(finalUrl, buf); } catch (_) {}
                            }
                            return buf;
                        });
                    };
                }
            } catch (_) {}

            if (!bodyTapped && typeof resp.clone === 'function') {
                try {
                    resp.clone().arrayBuffer().then((buf) => {
                        if (!tapped) {
                            tapped = true;
                            ingestApiResponseBuffer(finalUrl, buf);
                        }
                    }).catch(() => {});
                } catch (_) {}
            }
        } catch (_) {}
    }

    if (typeof window.fetch === 'function') {
        const origFetch = window.fetch;
        window.fetch = function (...args) {
            let reqUrl = '';
            try {
                reqUrl = typeof args[0] === 'string' ? args[0] : ((args[0] && args[0].url) || '');
                if (reqUrl.toLowerCase().includes('channel/enter') && args[1] && args[1].body) {
                    const bodyText = decodeRequestBodyText(args[1].body);
                    if (bodyText) {
                        const reqBody = JSON.parse(bodyText);
                        if (reqBody && reqBody.channel) {
                            const ch = normalizeOopzChannelId(reqBody.channel);
                            if (ch.length >= 4) oopzEnteredChannelId = ch;
                        }
                    }
                }
            } catch (_) {}

            const p = origFetch.apply(this, args);
            if (p && typeof p.then === 'function') {
                return p.then((resp) => {
                    try {
                        const finalUrl = (resp && resp.url) || reqUrl;
                        tapFetchResponse(finalUrl, resp);
                    } catch (_) {}
                    return resp;
                });
            }
            return p;
        };
    }

    if (window.XMLHttpRequest && window.XMLHttpRequest.prototype) {
        const origOpen = window.XMLHttpRequest.prototype.open;
        if (typeof origOpen === 'function') {
            window.XMLHttpRequest.prototype.open = function (method, url, ...rest) {
                try { this.__vvUrl = String(url || ''); } catch (_) {}
                return origOpen.call(this, method, url, ...rest);
            };
        }

        const origSend = window.XMLHttpRequest.prototype.send;
        window.XMLHttpRequest.prototype.send = function (...args) {
            try {
                this.addEventListener('load', () => {
                    try {
                        const reqUrl = this.__vvUrl || this.responseURL || '';
                        const rt = this.responseType || '';
                        if (rt === '' || rt === 'text') {
                            if (typeof this.responseText === 'string') {
                                ingestApiResponseText(reqUrl, this.responseText);
                            }
                        } else if (rt === 'json') {
                            if (this.response && typeof this.response === 'object') {
                                ingestApiParsedObject(reqUrl, this.response);
                            }
                        } else if (rt === 'arraybuffer') {
                            ingestApiResponseBuffer(reqUrl, this.response);
                        } else if (rt === 'blob' && typeof Blob !== 'undefined' && this.response instanceof Blob) {
                            const b = this.response;
                            const bt = (b.type || '').toLowerCase();
                            if (b.size >= 2 && b.size <= 512 * 1024 && (!bt || bt.includes('json') || bt.includes('text'))) {
                                b.text().then((txt) => ingestApiResponseText(reqUrl, txt)).catch(() => {});
                            }
                        }
                    } catch (_) {}
                });
            } catch (_) {}
            return origSend.apply(this, args);
        };
    }

    if (typeof NativeWebSocket === 'function') {
        try {
            const WrappedPageWebSocket = function (url, protocols) {
                const sock = protocols !== undefined
                    ? new NativeWebSocket(url, protocols)
                    : new NativeWebSocket(url);
                try {
                    const urlStr = String(url || '');
                    if (!/^wss?:\/\/(127\.0\.0\.1|localhost):41957\b/i.test(urlStr)) {
                        sock.addEventListener('message', (ev) => {
                            try {
                                const d = ev && ev.data;
                                if (typeof d === 'string') {
                                    ingestJsonTextSafe(d);
                                } else if (d instanceof ArrayBuffer) {
                                    ingestArrayBufferJsonSafe(d);
                                } else if (typeof Blob !== 'undefined' && d instanceof Blob && d.size >= 2 && d.size <= 512 * 1024) {
                                    d.text().then(ingestJsonTextSafe).catch(() => {});
                                }
                            } catch (_) {}
                        });
                    }
                } catch (_) {}
                return sock;
            };
            WrappedPageWebSocket.prototype = NativeWebSocket.prototype;
            WrappedPageWebSocket.CONNECTING = NativeWebSocket.CONNECTING;
            WrappedPageWebSocket.OPEN = NativeWebSocket.OPEN;
            WrappedPageWebSocket.CLOSING = NativeWebSocket.CLOSING;
            WrappedPageWebSocket.CLOSED = NativeWebSocket.CLOSED;
            try { Object.setPrototypeOf(WrappedPageWebSocket, NativeWebSocket); } catch (_) {}
            window.WebSocket = WrappedPageWebSocket;
        } catch (_) {}
    }

    let idbScanCount = 0;
    let idbScanInProgress = false;
    let lastIdbScanAt = 0;

    function scanOopzIndexedDbForUsers() {
        if (PLATFORM !== 'oopz') return;
        if (!window.indexedDB || typeof window.indexedDB.databases !== 'function') return;
        if (idbScanInProgress || idbScanCount >= 3) return;
        const now = Date.now();
        if (now - lastIdbScanAt < 15000) return;

        idbScanInProgress = true;
        idbScanCount++;
        lastIdbScanAt = now;

        window.indexedDB.databases().then((dbs) => {
            if (!Array.isArray(dbs) || dbs.length === 0) {
                idbScanInProgress = false;
                return;
            }
            let pendingDbs = 0;
            for (const dbInfo of dbs.slice(0, 6)) {
                if (!dbInfo || !dbInfo.name) continue;
                pendingDbs++;
                try {
                    const req = window.indexedDB.open(dbInfo.name);
                    req.onsuccess = () => {
                        const db = req.result;
                        try {
                            const storeNames = Array.from(db.objectStoreNames || []).slice(0, 16);
                            if (storeNames.length === 0) {
                                db.close();
                                if (--pendingDbs <= 0) idbScanInProgress = false;
                                return;
                            }
                            const tx = db.transaction(storeNames, 'readonly');
                            for (const storeName of storeNames) {
                                try {
                                    const store = tx.objectStore(storeName);
                                    const curReq = store.openCursor();
                                    let count = 0;
                                    curReq.onsuccess = () => {
                                        const cursor = curReq.result;
                                        if (!cursor || count >= 1000) return;
                                        count++;
                                        const val = cursor.value;
                                        if (typeof val === 'string') {
                                            ingestJsonTextSafe(val);
                                        } else if (val && typeof val === 'object') {
                                            walkJsonForUsers(val, 0, '');
                                        }
                                        try { cursor.continue(); } catch (_) {}
                                    };
                                } catch (_) {}
                            }
                            tx.oncomplete = tx.onerror = tx.onabort = () => {
                                try { db.close(); } catch (_) {}
                                if (--pendingDbs <= 0) idbScanInProgress = false;
                            };
                        } catch (_) {
                            try { db.close(); } catch (_) {}
                            if (--pendingDbs <= 0) idbScanInProgress = false;
                        }
                    };
                    req.onerror = req.onblocked = () => {
                        if (--pendingDbs <= 0) idbScanInProgress = false;
                    };
                } catch (_) {
                    if (--pendingDbs <= 0) idbScanInProgress = false;
                }
            }
            if (pendingDbs === 0) {
                idbScanInProgress = false;
            }
        }).catch(() => {
            idbScanInProgress = false;
        });
    }

    let lsScanCount = 0;
    let lastLsScanAt = 0;

    function ingestLocalStorageValue(val) {
        if (typeof val !== 'string' || val.length < 2 || val.length > 1024 * 1024) return;
        if (val[0] === '{' || val[0] === '[') {
            ingestJsonTextSafe(val);
        } else if (val[0] === '"' && val[val.length - 1] === '"') {
            try {
                const unwrapped = JSON.parse(val);
                if (typeof unwrapped === 'string') {
                    ingestJsonTextSafe(unwrapped);
                } else if (unwrapped && typeof unwrapped === 'object') {
                    walkJsonForUsers(unwrapped, 0, '');
                }
            } catch (_) {}
        }
    }

    function scanLocalStorageForUsers() {
        if (!window.localStorage || lsScanCount >= 6) return;
        const now = Date.now();
        if (now - lastLsScanAt < 10000) return;
        lsScanCount++;
        lastLsScanAt = now;

        try {
            const len = Math.min(window.localStorage.length || 0, 400);
            for (let i = 0; i < len; i++) {
                try {
                    const key = window.localStorage.key(i);
                    if (!key) continue;
                    if (!oopzSelfUid) {
                        const m = key.match(/^oopz_([0-9a-f]{24,40})_/i);
                        if (m && isHexUid(m[1])) {
                            oopzSelfUid = m[1];
                        }
                    }
                    const val = window.localStorage.getItem(key);
                    if (!oopzSelfUid && key.includes('user_detail_cache_key') && typeof val === 'string') {
                        try {
                            let inner = JSON.parse(val);
                            if (typeof inner === 'string') inner = JSON.parse(inner);
                            if (inner && inner.data && isHexUid(inner.data.uid)) {
                                oopzSelfUid = inner.data.uid;
                            }
                        } catch (_) {}
                    }
                    ingestLocalStorageValue(val);
                } catch (_) {}
            }
        } catch (_) {}
    }

    if (typeof Storage !== 'undefined' && Storage.prototype && typeof Storage.prototype.setItem === 'function') {
        try {
            const origSetItem = Storage.prototype.setItem;
            Storage.prototype.setItem = function (key, value) {
                origSetItem.call(this, key, value);
                try {
                    if (this === window.localStorage &&
                        typeof value === 'string' &&
                        value.length >= 2 &&
                        value.length <= 1024 * 1024 &&
                        (value[0] === '{' || value[0] === '[' || value[0] === '"')) {
                        Promise.resolve().then(() => ingestLocalStorageValue(value)).catch(() => {});
                    }
                } catch (_) {}
            };
        } catch (_) {}
    }

    if (PLATFORM === 'oopz') {
        window.setTimeout(scanLocalStorageForUsers, 1500);
        window.setTimeout(scanOopzIndexedDbForUsers, 3000);
    }

    // =========================================================================
    // 6. Platform DOM Scraping (Oopz / KOOK / Discord) + Track Correlation
    // =========================================================================
    function extractAvatarUrl(el) {
        if (!el) return '';
        const img = el.querySelector('img[src]');
        if (img && img.src) return img.src;
        const bgEl = el.querySelector('[style*="background-image"]');
        if (bgEl) {
            const m = (bgEl.style.backgroundImage || '').match(/url\(["']?([^"')]+)["']?\)/i);
            if (m && m[1]) return m[1];
        }
        return '';
    }

    function scrapeDiscordVoiceState(activePc) {
        let selfName = '';
        const selfNameEl = document.querySelector('[class*="panels"] [class*="title"], [class*="panels"] [class*="nameTag"] [class*="text-"]');
        if (selfNameEl) selfName = (selfNameEl.textContent || '').trim();

        const rtcBar = document.querySelector('[class*="rtcConnectionStatus"], [aria-label*="Voice Connected"], [aria-label*="语音已连接"]');
        const channelEl = document.querySelector('[class*="rtcConnectionStatus"] a, [class*="channel"] [class*="subtext"]');
        const channelName = channelEl ? (channelEl.textContent || '').trim() : '';

        const participants = [];
        const rows = document.querySelectorAll('[class*="voiceUser"], [class*="voiceUserSummary"] ~ *');
        const seen = new Set();

        for (const row of rows) {
            const nameEl = row.querySelector('[class*="username"], [data-dnd-name], [class*="name"]');
            const rawName = (row.getAttribute('data-dnd-name') || (nameEl && nameEl.textContent) || '').trim();
            if (!rawName || seen.has(rawName)) continue;
            seen.add(rawName);

            const avatarUrl = extractAvatarUrl(row);
            const isSelf = !!selfName && rawName.toLowerCase() === selfName.toLowerCase();
            const isSpeaking = !!(row.querySelector('[class*="avatarSpeaking"], [class*="speaking"]') ||
                (row.className && String(row.className).includes('speaking')));

            participants.push({
                id: 'discord:' + rawName,
                name: rawName,
                avatarUrl: avatarUrl,
                isSelf: isSelf,
                isSpeaking: isSpeaking
            });
        }

        const inVoiceChannel = !!rtcBar || activePc || capturedTracks.size > 0;
        return { inVoiceChannel, channelName, selfName, participants };
    }

    function scrapeKookVoiceState(activePc) {
        let selfName = '';
        const selfEl = document.querySelector('.user-info .username, [class*="user-panel"] [class*="name"], [class*="me-info"] [class*="name"]');
        if (selfEl) selfName = (selfEl.textContent || '').trim();

        const voiceStatus = document.querySelector('[class*="voice-state"], [class*="rtc-status"], [class*="voice-bar"], [class*="audio-bar"]');
        const channelEl = document.querySelector('[class*="voice-state"] [class*="channel"], [class*="audio-channel-name"]');
        const channelName = channelEl ? (channelEl.textContent || '').trim() : '';

        const participants = [];
        const rows = document.querySelectorAll('[class*="voice-user"], [class*="audio-user"], [class*="channel-voice-user"], [class*="voice-member"]');
        const seen = new Set();

        for (const row of rows) {
            const nameEl = row.querySelector('[class*="name"], [class*="nick"], span');
            const rawName = ((nameEl && nameEl.textContent) || '').trim();
            if (!rawName || seen.has(rawName)) continue;
            seen.add(rawName);

            const avatarUrl = extractAvatarUrl(row);
            const isSelf = !!selfName && rawName.toLowerCase() === selfName.toLowerCase();
            const isSpeaking = !!(row.querySelector('[class*="speaking"], [class*="active"]') ||
                (row.className && String(row.className).includes('speaking')));

            participants.push({
                id: 'kook:' + rawName,
                name: rawName,
                avatarUrl: avatarUrl,
                isSelf: isSelf,
                isSpeaking: isSpeaking
            });
        }

        const inVoiceChannel = !!voiceStatus || activePc || capturedTracks.size > 0;
        return { inVoiceChannel, channelName, selfName, participants };
    }

    function scrapeOopzVoiceState(activePc) {
        let selfName = '';
        const selfEl = document.querySelector('[class*="self"] [class*="name"], [class*="my-info"] [class*="name"], [class*="user-card"] [class*="name"]');
        if (selfEl) selfName = (selfEl.textContent || '').trim();

        const voicePanel = document.querySelector('[class*="voice"], [class*="room-audio"], [class*="channel-connected"]');
        const channelEl = document.querySelector('[class*="voice"] [class*="channel-name"], [class*="room-title"]');
        const channelName = channelEl ? (channelEl.textContent || '').trim() : 'Oopz 语音频道';

        const participants = [];
        const rows = document.querySelectorAll('[class*="voice-member"], [class*="voice-user"], [class*="member-item"], [class*="room-user"]');
        const seen = new Set();

        for (const row of rows) {
            const nameEl = row.querySelector('[class*="name"], [class*="nickname"], span');
            const rawName = ((nameEl && nameEl.textContent) || '').trim();
            if (!rawName || rawName.length > 48 || seen.has(rawName)) continue;
            seen.add(rawName);

            const avatarUrl = extractAvatarUrl(row);
            const isSelf = !!selfName && rawName.toLowerCase() === selfName.toLowerCase();
            const isSpeaking = !!(row.querySelector('[class*="speaking"], [class*="talk"]') ||
                (row.className && String(row.className).includes('speak')));

            participants.push({
                id: 'oopz:' + rawName,
                name: rawName,
                avatarUrl: avatarUrl,
                isSelf: isSelf,
                isSpeaking: isSpeaking
            });
        }

        const inVoiceChannel = activePc || capturedTracks.size > 0 || (participants.length > 0 && !!voicePanel);
        return { inVoiceChannel, channelName, selfName, participants };
    }

    function lookupUserByIdOrAliases(idStr) {
        if (!idStr) return null;
        const candidateKeys = new Set();
        for (const k of expandIdVariants(idStr)) {
            candidateKeys.add(k);
            const aliases = userIdAliases.get(k);
            if (aliases) {
                for (const a of aliases) {
                    for (const av of expandIdVariants(a)) {
                        candidateKeys.add(av);
                    }
                }
            }
        }

        let bestName = '';
        let bestAvatar = '';
        for (const k of candidateKeys) {
            const hit = networkUserDirectory.get(k);
            if (!hit) continue;
            if (!bestName && hit.name) bestName = hit.name;
            if (!bestAvatar && hit.avatarUrl) bestAvatar = hit.avatarUrl;
            if (bestName && bestAvatar) break;
        }
        if (!bestName && !bestAvatar) return null;
        return { id: idStr, name: bestName, avatarUrl: bestAvatar, updatedAt: Date.now() };
    }

    function lookupNetworkUserForTrack(t) {
        const sdkUid = rtcTrackToUid.get(t.trackId) || '';
        if (sdkUid) {
            const sdkHit = lookupUserByIdOrAliases(sdkUid);
            if (sdkHit) return sdkHit;
        }

        const hintMsid = sdpTrackHints.get(t.trackId) || '';
        const hintCname = sdpTrackHints.get(t.trackId + ':cname') || '';
        const tokens = [sdkUid, t.streamId, t.trackId, hintMsid, hintCname].filter(Boolean);
        for (const tok of tokens) {
            const hit = lookupUserByIdOrAliases(tok);
            if (hit) return hit;
            for (const [idKey, info] of networkUserDirectory.entries()) {
                if (idKey.length >= 4 && tok.includes(idKey) && (info.name || info.avatarUrl)) {
                    return info;
                }
            }
        }
        return null;
    }

    const trackParticipantMap = new Map(); // trackId -> participant.id

    function buildCorrelatedState() {
        syncSdkTrackUidMappings();
        const activePc = hasActiveVoicePeerConnection();
        let scraped;
        if (PLATFORM === 'discord') scraped = scrapeDiscordVoiceState(activePc);
        else if (PLATFORM === 'kook') scraped = scrapeKookVoiceState(activePc);
        else scraped = scrapeOopzVoiceState(activePc);

        for (const [tid, rec] of Array.from(capturedTracks.entries())) {
            if (!rec.track || rec.track.readyState === 'ended' || isLocalSenderTrack(tid)) {
                cleanupTrack(tid);
            }
        }

        const allTrackRecords = Array.from(capturedTracks.values());
        const remoteParticipants = scraped.participants.filter((p) => !p.isSelf);
        const now = Date.now();

        let visibleTrackRecords;
        if (activeSdkSessionCount > 0) {
            if (activeSdkRemoteTrackIds.size > 0) {
                const sdkMatched = allTrackRecords.filter((t) => activeSdkRemoteTrackIds.has(t.trackId));
                const byUid = new Map();
                const unkeyed = [];
                for (const t of sdkMatched) {
                    const sdkUid = rtcTrackToUid.get(t.trackId) || '';
                    if (!sdkUid) {
                        unkeyed.push(t);
                        continue;
                    }
                    const existing = byUid.get(sdkUid);
                    if (!existing) {
                        byUid.set(sdkUid, t);
                    } else {
                        const preferredId = sdkUidPrimaryTrackId.get(sdkUid);
                        const tPreferred = preferredId === t.trackId;
                        const ePreferred = preferredId === existing.trackId;
                        if (tPreferred && !ePreferred) {
                            byUid.set(sdkUid, t);
                        } else if (tPreferred === ePreferred &&
                            (t.lastActiveAt > existing.lastActiveAt || t.rms > existing.rms)) {
                            byUid.set(sdkUid, t);
                        }
                    }
                }
                visibleTrackRecords = [...byUid.values(), ...unkeyed];
            } else {
                visibleTrackRecords = allTrackRecords.filter((t) =>
                    !t.track.muted || t.rms > 0.004 || (now - t.lastActiveAt) < 2000
                );
            }
        } else {
            const pairedTrackIds = new Set();
            for (const t of allTrackRecords) {
                if (trackParticipantMap.has(t.trackId)) {
                    pairedTrackIds.add(t.trackId);
                }
            }
            visibleTrackRecords = allTrackRecords.filter((t) =>
                !(t.track.muted === true && t.lastActiveAt === 0 && !pairedTrackIds.has(t.trackId))
            );
        }

        const visibleSet = new Set(visibleTrackRecords);
        for (const t of allTrackRecords) {
            t.suppressed = !visibleSet.has(t);
        }

        const activeTracks = visibleTrackRecords.filter((t) => (now - t.lastActiveAt) < 1200 || t.rms > 0.008);
        const speakingDom = remoteParticipants.filter((p) => p.isSpeaking);
        if (activeTracks.length === 1 && speakingDom.length === 1) {
            trackParticipantMap.set(activeTracks[0].trackId, speakingDom[0].id);
        }

        const assignedParticipantIds = new Set(trackParticipantMap.values());
        for (const t of visibleTrackRecords) {
            if (!trackParticipantMap.has(t.trackId)) {
                const candidate = remoteParticipants.find((p) => !assignedParticipantIds.has(p.id));
                if (candidate) {
                    trackParticipantMap.set(t.trackId, candidate.id);
                    assignedParticipantIds.add(candidate.id);
                }
            }
        }

        let hasUnresolvedTrack = false;
        const channelRemoteUids = [];
        if (PLATFORM === 'oopz') {
            const normalizedAgoraCh = normalizeOopzChannelId(activeAgoraChannelId);
            const normalizedEnteredCh = normalizeOopzChannelId(oopzEnteredChannelId);
            let memberSet = (normalizedAgoraCh && oopzChannelMembers.get(normalizedAgoraCh)) ||
                (normalizedEnteredCh && oopzChannelMembers.get(normalizedEnteredCh)) ||
                null;
            if (!memberSet && oopzSelfUid && oopzChannelMembers.size > 0) {
                for (const [, set] of oopzChannelMembers.entries()) {
                    if (set.has(oopzSelfUid)) {
                        memberSet = set;
                        break;
                    }
                }
            }
            if (memberSet) {
                for (const uid of memberSet) {
                    if (!oopzSelfUid || uid.toLowerCase() !== oopzSelfUid.toLowerCase()) {
                        channelRemoteUids.push(uid);
                    }
                }
            }
        }

        const assignedChannelUids = new Set();
        for (const t of visibleTrackRecords) {
            const nu = lookupNetworkUserForTrack(t);
            if (nu && nu.id) {
                assignedChannelUids.add(nu.id);
            }
        }

        const participantById = new Map(remoteParticipants.map((p) => [p.id, p]));
        const tracks = visibleTrackRecords.map((t, idx) => {
            const pId = trackParticipantMap.get(t.trackId);
            const p = pId ? participantById.get(pId) : null;
            let netUser = !p ? lookupNetworkUserForTrack(t) : null;

            if (!p && (!netUser || !netUser.name) && channelRemoteUids.length > 0) {
                let candUid = channelRemoteUids.find((u) => {
                    if (assignedChannelUids.has(u)) return false;
                    const info = lookupUserByIdOrAliases(u);
                    return !!(info && info.name);
                }) || channelRemoteUids.find((u) => !assignedChannelUids.has(u)) || '';
                if (candUid) {
                    assignedChannelUids.add(candUid);
                    const sdkUid = rtcTrackToUid.get(t.trackId) || '';
                    if (visibleTrackRecords.length === 1 && channelRemoteUids.length === 1 && sdkUid) {
                        linkUserAliases([...expandIdVariants(sdkUid), ...expandIdVariants(candUid)]);
                    }
                    netUser = lookupUserByIdOrAliases(candUid) || { id: candUid, name: '', avatarUrl: '' };
                }
            }

            if (!p && (!netUser || !netUser.name)) {
                hasUnresolvedTrack = true;
            }
            const resolvedName = (p && p.name) || (netUser && netUser.name) || ('发言人 ' + (idx + 1));
            const resolvedId = p ? p.id : (netUser ? ('net:' + netUser.id) : ('track:' + t.trackId));
            const rawAvatar = (p && p.avatarUrl) || (netUser && netUser.avatarUrl) || '';
            const resolvedAvatar = requestAvatarDataUrl(rawAvatar);
            return {
                trackSlot: t.slot,
                trackId: t.trackId,
                sampleRate: t.sampleRate,
                speakerId: resolvedId,
                displayName: resolvedName,
                avatarUrl: resolvedAvatar,
                isSpeaking: t.rms > 0.008 || (p ? p.isSpeaking : false)
            };
        });

        if (hasUnresolvedTrack && PLATFORM === 'oopz') {
            scanLocalStorageForUsers();
            scanOopzIndexedDbForUsers();
        }

        return {
            type: 'state',
            marker: VV_BRIDGE_MARKER,
            platform: PLATFORM,
            title: document ? document.title : '',
            inVoiceChannel: scraped.inVoiceChannel,
            channelName: scraped.channelName,
            selfName: scraped.selfName,
            tracks: tracks,
            participants: remoteParticipants
        };
    }

    const avatarDataUrlCache = new Map();
    const avatarFetchInFlight = new Set();
    const avatarFailedUrls = new Set();

    function drawBitmapToPngDataUrl(drawable) {
        if (!document) return '';
        const canvas = document.createElement('canvas');
        canvas.width = 64;
        canvas.height = 64;
        const ctx = canvas.getContext('2d');
        if (!ctx) return '';
        const sw = drawable.width || drawable.naturalWidth || 64;
        const sh = drawable.height || drawable.naturalHeight || 64;
        const size = Math.min(sw, sh);
        const sx = Math.max(0, Math.floor((sw - size) / 2));
        const sy = Math.max(0, Math.floor((sh - size) / 2));
        ctx.drawImage(drawable, sx, sy, size, size, 0, 0, 64, 64);
        return canvas.toDataURL('image/png');
    }

    function fallbackLoadAvatarImage(rawUrl) {
        try {
            const img = new Image();
            img.crossOrigin = 'anonymous';
            img.referrerPolicy = 'strict-origin-when-cross-origin';
            img.onload = () => {
                try {
                    const dataUrl = drawBitmapToPngDataUrl(img);
                    if (dataUrl && dataUrl.startsWith('data:image/png')) {
                        avatarDataUrlCache.set(rawUrl, dataUrl);
                        pushDomState(true);
                    } else {
                        avatarFailedUrls.add(rawUrl);
                    }
                } catch (_) {
                    avatarFailedUrls.add(rawUrl);
                } finally {
                    avatarFetchInFlight.delete(rawUrl);
                }
            };
            img.onerror = () => {
                avatarFailedUrls.add(rawUrl);
                avatarFetchInFlight.delete(rawUrl);
            };
            img.src = rawUrl;
        } catch (_) {
            avatarFailedUrls.add(rawUrl);
            avatarFetchInFlight.delete(rawUrl);
        }
    }

    function requestAvatarDataUrl(rawUrl) {
        if (!rawUrl || typeof rawUrl !== 'string') return '';
        if (rawUrl.startsWith('data:image/')) return rawUrl;
        if (avatarDataUrlCache.has(rawUrl)) return avatarDataUrlCache.get(rawUrl);
        if (avatarFailedUrls.has(rawUrl) || avatarFetchInFlight.has(rawUrl)) return rawUrl;

        avatarFetchInFlight.add(rawUrl);
        if (nativeFetch && typeof createImageBitmap === 'function') {
            nativeFetch(rawUrl, { credentials: 'include' })
                .then((resp) => {
                    if (!resp || !resp.ok) throw new Error('http ' + (resp ? resp.status : 0));
                    return resp.blob();
                })
                .then((blob) => createImageBitmap(blob))
                .then((bitmap) => {
                    try {
                        const dataUrl = drawBitmapToPngDataUrl(bitmap);
                        if (dataUrl && dataUrl.startsWith('data:image/png')) {
                            avatarDataUrlCache.set(rawUrl, dataUrl);
                            avatarFetchInFlight.delete(rawUrl);
                            pushDomState(true);
                            return;
                        }
                        throw new Error('empty canvas');
                    } finally {
                        try { bitmap.close(); } catch (_) {}
                    }
                })
                .catch(() => fallbackLoadAvatarImage(rawUrl));
        } else {
            fallbackLoadAvatarImage(rawUrl);
        }
        return rawUrl;
    }

    let lastStateJson = '';
    let lastHeartbeatAt = 0;

    function pushDomState(force) {
        if (!wsOpen || !ws || ws.readyState !== WebSocket.OPEN) return;
        const state = buildCorrelatedState();
        const compactKey = JSON.stringify({
            p: state.platform,
            v: state.inVoiceChannel,
            c: state.channelName,
            t: state.tracks.map((x) => [x.trackSlot, x.trackId, x.speakerId, x.displayName, x.avatarUrl, x.isSpeaking]),
            u: state.participants.map((x) => [x.id, x.name, x.avatarUrl, x.isSpeaking])
        });
        const changed = compactKey !== lastStateJson;
        const now = Date.now();
        if (force || changed || (now - lastHeartbeatAt) >= 2500) {
            if (changed) {
                const activeCh = normalizeOopzChannelId(activeAgoraChannelId || oopzEnteredChannelId);
                const chSet = activeCh ? oopzChannelMembers.get(activeCh) : null;
                console.info(
                    '[VoicierVoice v1.6.0] sdkSessions=' + activeSdkSessionCount +
                    ', sdkTracks=' + activeSdkRemoteTrackIds.size +
                    ', visibleTracks=' + state.tracks.length +
                    ', uids=' + state.tracks.map((x) => rtcTrackToUid.get(x.trackId) || '-').join('|') +
                    ', ch=' + (activeCh || '-') +
                    ', chMembers=' + (chSet ? chSet.size : 0) +
                    ', fetch=' + fetchJsonHits + '/' + fetchApiHits +
                    ', irisEv=' + irisEventHits +
                    ', dirSize=' + networkUserDirectory.size +
                    ', aliasSize=' + userIdAliases.size +
                    ', names=' + state.tracks.map((x) => x.displayName).join('|')
                );
            }
            lastStateJson = compactKey;
            lastHeartbeatAt = now;
            sendJson(state);
        }
    }

    try {
        Object.defineProperty(window, '__vvDebug', {
            configurable: true,
            writable: false,
            value: () => {
                const activeCh = normalizeOopzChannelId(activeAgoraChannelId || oopzEnteredChannelId);
                const chSet = activeCh ? oopzChannelMembers.get(activeCh) : null;
                return {
                    version: '1.6.0',
                    sdkSessions: activeSdkSessionCount,
                    sdkTracks: activeSdkRemoteTrackIds.size,
                    rtcTrackToUid: Array.from(rtcTrackToUid.entries()),
                    activeChannelId: activeCh,
                    selfUid: oopzSelfUid,
                    channelMembersCount: chSet ? chSet.size : 0,
                    fetchApiHits: fetchApiHits,
                    fetchJsonHits: fetchJsonHits,
                    irisEventHits: irisEventHits,
                    avatarCacheSize: avatarDataUrlCache.size,
                    dirSize: networkUserDirectory.size,
                    aliasSize: userIdAliases.size,
                    tracks: buildCorrelatedState().tracks
                };
            }
        });
    } catch (_) {}

    connectWebSocket();
    window.setInterval(() => {
        for (const pc of peerConnections) {
            scanPeerConnectionReceivers(pc);
        }
        const now = Date.now();
        for (const [tid, rec] of Array.from(capturedTracks.entries())) {
            if (rec.suppressed && !activeSdkRemoteTrackIds.has(tid) && rec.rms < 0.001 && (now - rec.lastActiveAt) > 4000) {
                cleanupTrack(tid);
            }
        }
        syncAllMediaElementsMuteState();
        pushDomState(false);
    }, 800);
})();
