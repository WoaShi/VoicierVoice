// ==UserScript==
// @name         VoicierVoice Comm Bridge
// @namespace    https://github.com/WoaShi/VoicierVoice
// @version      1.9.0
// @description  Intercepts isolated WebRTC remote audio tracks in Oopz, KOOK, and Discord (including Flutter/Agora/TRTC Web Audio) for per-speaker VoicierVoice real-time denoising.
// @author       VoicierVoice
// @match        https://web.oopz.cn/*
// @match        https://oopz.cn/*
// @match        https://discord.com/*
// @match        https://ptb.discord.com/*
// @match        https://canary.discord.com/*
// @match        https://www.kookapp.cn/*
// @match        https://kookapp.cn/*
// @match        https://www.kaiheila.cn/*
// @match        https://kaiheila.cn/*
// @run-at       document-start
// @grant        none
// @noframes
// ==/UserScript==

(function () {
    'use strict';

    try {
        if (window.top !== window.self) {
            return;
        }
    } catch (_) {
        return;
    }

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
        if (host.includes('kook') || host.includes('kaiheila')) return 'kook';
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
        return !!(wsOpen && ws && ws.readyState === NativeWebSocket.OPEN &&
            !bridgePassthroughForced &&
            sharedAudioCtx && sharedAudioCtx.state === 'running');
    }

    function sendJson(payload) {
        if (!ws || ws.readyState !== NativeWebSocket.OPEN) return;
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
        if (ws && (ws.readyState === NativeWebSocket.OPEN || ws.readyState === NativeWebSocket.CONNECTING)) {
            return;
        }

        let sock;
        try {
            sock = new NativeWebSocket(WS_ENDPOINT);
            sock.binaryType = 'arraybuffer';
            ws = sock;
        } catch (_) {
            wsOpen = false;
            syncAllMediaElementsMuteState();
            scheduleReconnect();
            return;
        }

        sock.addEventListener('open', () => {
            if (ws !== sock) return;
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

        sock.addEventListener('message', (ev) => {
            if (ws !== sock || typeof ev.data !== 'string') return;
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
            if (ws !== sock) return;
            ws = null;
            wsOpen = false;
            bridgePassthroughForced = false;
            syncAllMediaElementsMuteState();
            scheduleReconnect();
        };

        sock.addEventListener('close', handleDisconnect);
        sock.addEventListener('error', handleDisconnect);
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
        this._pool = [];
        this._buf = new Float32Array(480);
        this._pos = 0;
        this._energySum = 0;
        this._stopped = false;
        this._paused = !!opts.paused;
        this.port.onmessage = (e) => {
            const d = e && e.data;
            if (!d) return;
            if (d.cmd === 'stop') {
                this._stopped = true;
                this._pool.length = 0;
            } else if (d.cmd === 'pause') {
                this._paused = true;
                this._pos = 0;
                this._energySum = 0;
            } else if (d.cmd === 'resume') {
                this._paused = false;
            } else if (d.cmd === 'recycle' && d.buffer instanceof ArrayBuffer && d.buffer.byteLength === 480 * 4) {
                if (this._pool.length < 8) {
                    this._pool.push(new Float32Array(d.buffer));
                }
            }
        };
    }

    process(inputs) {
        if (this._stopped) return false;
        if (this._paused) return true;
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
                this._buf = this._pool.length > 0 ? this._pool.pop() : new Float32Array(480);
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
    const workletReadyByCtx = new WeakMap(); // AudioContext -> Promise<boolean>
    let silentSinkGain = null;
    let vvTrustedScriptUrlPolicy = null;

    function toTrustedScriptUrl(url) {
        try {
            if (window.trustedTypes && typeof window.trustedTypes.createPolicy === 'function') {
                if (!vvTrustedScriptUrlPolicy) {
                    vvTrustedScriptUrlPolicy = window.trustedTypes.createPolicy('vv-worklet-url', {
                        createScriptURL: (s) => s
                    });
                }
                return vvTrustedScriptUrlPolicy.createScriptURL(url);
            }
        } catch (_) {}
        return url;
    }

    function getOrCreateAudioContext() {
        if (sharedAudioCtx && sharedAudioCtx.state === 'closed') {
            sharedAudioCtx = null;
            silentSinkGain = null;
        }
        if (!sharedAudioCtx) {
            const Ctx = window.AudioContext || window.webkitAudioContext;
            if (!Ctx) return null;
            try {
                const ctx = new Ctx({ latencyHint: 'interactive' });
                ctx.__vvInternalAudioCtx = true;
                const sink = ctx.createGain();
                sink.gain.value = 0.0;
                sink.connect(ctx.destination);
                sharedAudioCtx = ctx;
                silentSinkGain = sink;
                ctx.addEventListener('statechange', () => {
                    if (ctx === sharedAudioCtx && ctx.state === 'closed') {
                        sharedAudioCtx = null;
                        silentSinkGain = null;
                    }
                    syncAllMediaElementsMuteState();
                });
            } catch (_) {
                sharedAudioCtx = null;
                silentSinkGain = null;
                return null;
            }
        }

        if (sharedAudioCtx.state === 'suspended') {
            sharedAudioCtx.resume().catch(() => {});
        }

        return sharedAudioCtx;
    }

    function ensureWorkletLoaded(ctx) {
        if (!ctx || ctx.state === 'closed' || !ctx.audioWorklet || typeof Blob === 'undefined') {
            return Promise.resolve(false);
        }
        let p = workletReadyByCtx.get(ctx);
        if (!p) {
            try {
                const blob = new Blob([WORKLET_CODE], { type: 'application/javascript' });
                const rawUrl = URL.createObjectURL(blob);
                const moduleUrl = toTrustedScriptUrl(rawUrl);
                p = ctx.audioWorklet.addModule(moduleUrl)
                    .then(() => {
                        try { URL.revokeObjectURL(rawUrl); } catch (_) {}
                        return true;
                    })
                    .catch(() => {
                        try { URL.revokeObjectURL(rawUrl); } catch (_) {}
                        if (workletReadyByCtx.get(ctx) === p) {
                            workletReadyByCtx.delete(ctx);
                        }
                        return false;
                    });
                workletReadyByCtx.set(ctx, p);
            } catch (_) {
                return Promise.resolve(false);
            }
        }
        return p;
    }

    let audioPacketBuf = new ArrayBuffer(12 + 480 * 4);
    let audioPacketBytes = new Uint8Array(audioPacketBuf);
    let audioPacketView = new DataView(audioPacketBuf);
    let audioPacketF32 = new Float32Array(audioPacketBuf, 12);

    function sendAudioFrameBinary(trackSlot, sampleRate, samplesFloat32) {
        if (!isBridgeAudioActive()) return;
        const rec = slotToTrack.get(trackSlot);
        if (!rec || rec.suppressed) return;
        if (ws.bufferedAmount >= 512 * 1024) return;

        const neededBytes = 12 + samplesFloat32.byteLength;
        if (neededBytes > audioPacketBuf.byteLength) {
            audioPacketBuf = new ArrayBuffer(neededBytes);
            audioPacketBytes = new Uint8Array(audioPacketBuf);
            audioPacketView = new DataView(audioPacketBuf);
            audioPacketF32 = new Float32Array(audioPacketBuf, 12);
        }

        audioPacketView.setUint8(0, 0x56);
        audioPacketView.setUint8(1, 0x56);
        audioPacketView.setUint8(2, 0x41);
        audioPacketView.setUint8(3, 0x31);
        audioPacketView.setUint16(4, trackSlot & 0xFFFF, true);
        audioPacketView.setUint16(6, 1, true);
        audioPacketView.setUint32(8, sampleRate >>> 0, true);
        if (samplesFloat32.length === audioPacketF32.length) {
            audioPacketF32.set(samplesFloat32);
        } else {
            new Float32Array(audioPacketBuf, 12, samplesFloat32.length).set(samplesFloat32);
        }

        try {
            ws.send(audioPacketBytes.subarray(0, neededBytes));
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
    const pcSdpMaps = new WeakMap();       // RTCPeerConnection -> { midToStreamId: Map, midToSsrc: Map }
    const sdpTrackIdToSsrc = new Map();    // SDP msid trackId -> audio ssrc
    const rtcTrackToUid = new Map();       // mediaStreamTrack.id -> SDK userId/uid string

    function getPcSdpMaps(pc, createIfMissing = false) {
        if (!pc) return null;
        let maps = pcSdpMaps.get(pc);
        if (!maps && createIfMissing) {
            maps = { midToStreamId: new Map(), midToSsrc: new Map() };
            pcSdpMaps.set(pc, maps);
        }
        return maps || null;
    }

    function resolveOwnerPeerConnectionForRecord(rec) {
        if (!rec) return null;
        if (rec.pc) return rec.pc;
        for (const pc of peerConnections) {
            try {
                if (typeof pc.getReceivers === 'function') {
                    for (const r of pc.getReceivers()) {
                        if (r && ((rec.receiver && r === rec.receiver) || (r.track && r.track.id === rec.trackId))) {
                            rec.pc = pc;
                            return pc;
                        }
                    }
                }
            } catch (_) {}
        }
        return null;
    }

    function setBoundedMap(map, key, value, maxSize = 512) {
        map.set(key, value);
        while (map.size > maxSize) {
            const firstKey = map.keys().next().value;
            if (firstKey === undefined) break;
            map.delete(firstKey);
        }
    }
    const discordSsrcToUid = new Map();    // audio ssrc string -> Discord user_id snowflake
    const discordUidSpeaking = new Map();  // Discord user_id snowflake -> boolean
    const discordVoiceChannelUids = new Set(); // Discord user_id snowflakes in current voice room
    let discordSelfUid = '';
    let discordVoiceGatewayHits = 0;
    let activeDiscordVoiceWs = null;
    const activeDiscordVoiceSockets = new Map(); // WebSocket -> { ssrcs: Set<string>, uids: Set<string> }
    const trackedTrtcClients = new Set();
    let activeSdkSessionCount = 0;
    const activeSdkRemoteTrackIds = new Set();
    const sdkUidPrimaryTrackId = new Map(); // sdkUid -> preferred MediaStreamTrack.id

    function isDiscordSnowflake(s) {
        return typeof s === 'string' && /^\d{17,20}$/.test(s.trim());
    }

    function extractDiscordSnowflakeFromToken(raw) {
        if (!raw || typeof raw !== 'string') return '';
        const s = raw.trim();
        if (isDiscordSnowflake(s)) return s;
        let m = s.match(/^a?(\d{17,20})(?:-\d+)?$/);
        if (m && m[1]) return m[1];
        m = s.match(/\/avatars\/(\d{17,20})\//);
        if (m && m[1]) return m[1];
        return '';
    }

    function extractDiscordSsrcFromToken(raw) {
        if (!raw || typeof raw !== 'string') return '';
        const m = raw.trim().match(/^a?\d{17,20}-(\d+)$/);
        return (m && m[1]) ? m[1] : '';
    }

    function resolveDiscordUidForTrack(rec) {
        if (PLATFORM !== 'discord' || !rec) return '';
        const existingUid = rtcTrackToUid.get(rec.trackId);
        if (existingUid) return existingUid;
        let uid = extractDiscordSnowflakeFromToken(rec.streamId);
        if (!uid && rec.mid !== undefined && rec.mid !== null) {
            const pcMaps = getPcSdpMaps(resolveOwnerPeerConnectionForRecord(rec), false);
            const midKey = String(rec.mid);
            const midStreamId = pcMaps ? (pcMaps.midToStreamId.get(midKey) || '') : '';
            uid = extractDiscordSnowflakeFromToken(midStreamId);
            if (!uid) {
                const ssrc = pcMaps ? (pcMaps.midToSsrc.get(midKey) || '') : '';
                if (ssrc) uid = discordSsrcToUid.get(ssrc) || '';
            }
        }
        if (!uid && rec.receiver && typeof rec.receiver.getSynchronizationSources === 'function') {
            try {
                const sources = rec.receiver.getSynchronizationSources();
                if (Array.isArray(sources)) {
                    for (const src of sources) {
                        if (src && src.source !== undefined && src.source !== null) {
                            const hit = discordSsrcToUid.get(String(src.source));
                            if (isDiscordSnowflake(hit)) {
                                uid = hit;
                                break;
                            }
                        }
                    }
                }
            } catch (_) {}
        }
        if (isDiscordSnowflake(uid) && (!discordSelfUid || uid !== discordSelfUid)) {
            rtcTrackToUid.set(rec.trackId, uid);
            discordVoiceChannelUids.add(uid);
            return uid;
        }
        return '';
    }

    function syncDiscordTrackUidMappings() {
        if (PLATFORM !== 'discord') return;
        for (const rec of capturedTracks.values()) {
            resolveDiscordUidForTrack(rec);
        }
    }

    const kookSsrcToUid = new Map();
    const kookMidToUid = new Map();
    const kookConsumerIdToUid = new Map();
    const kookCnameToUid = new Map();
    const kookUidSpeaking = new Map();
    const kookVoiceChannelUids = new Set();
    let kookSelfUid = '';
    let kookSelfName = '';
    let kookCurrentChannelId = '';
    let kookCurrentChannelName = '';
    let kookVoiceGatewayHits = 0;
    let activeKookVoiceWs = null;
    const activeKookVoiceSockets = new Map(); // WebSocket -> { roomId, uids, ssrcs, mids, consumerIds, cnames }

    function isKookUserId(s) {
        return typeof s === 'string' && /^\d{4,20}$/.test(s.trim());
    }

    function isKookProbeTrack(track, stream, transceiver) {
        if (PLATFORM !== 'kook') return false;
        const tid = (track && track.id) ? String(track.id) : '';
        const sid = (stream && stream.id) ? String(stream.id) : '';
        const hintMsid = tid ? (sdpTrackHints.get(tid) || '') : '';
        const hintCname = tid ? (sdpTrackHints.get(tid + ':cname') || '') : '';
        const mid = (transceiver && transceiver.mid !== undefined && transceiver.mid !== null) ? String(transceiver.mid) : '';
        return mid === 'qjp' ||
            /quickjoin-recv-probe/i.test(tid) ||
            /quickjoin-recv-probe/i.test(sid) ||
            /quickjoin-recv-probe/i.test(hintMsid) ||
            /quickjoin-recv-probe/i.test(hintCname);
    }

    function resetKookVoiceRoomState() {
        kookSsrcToUid.clear();
        kookMidToUid.clear();
        kookConsumerIdToUid.clear();
        kookCnameToUid.clear();
        kookUidSpeaking.clear();
        kookVoiceChannelUids.clear();
        kookCurrentChannelId = '';
        kookCurrentChannelName = '';
    }

    function resolveKookUidForTrack(rec) {
        if (PLATFORM !== 'kook' || !rec) return '';
        const existingUid = rtcTrackToUid.get(rec.trackId);
        if (existingUid) return existingUid;
        let uid = kookConsumerIdToUid.get(rec.trackId) || kookConsumerIdToUid.get(rec.streamId) || '';
        if (!uid && rec.mid !== undefined && rec.mid !== null && rec.mid !== '') {
            const midKey = String(rec.mid);
            uid = kookMidToUid.get(midKey) || '';
            const pcMaps = getPcSdpMaps(resolveOwnerPeerConnectionForRecord(rec), false);
            if (!uid && pcMaps) {
                const midSsrc = pcMaps.midToSsrc.get(midKey) || '';
                if (midSsrc) uid = kookSsrcToUid.get(midSsrc) || '';
            }
            if (!uid && pcMaps) {
                const midStreamId = pcMaps.midToStreamId.get(midKey) || '';
                if (midStreamId) uid = kookConsumerIdToUid.get(midStreamId) || '';
            }
        }
        if (!uid) {
            const ssrc = sdpTrackIdToSsrc.get(rec.trackId) || '';
            if (ssrc) uid = kookSsrcToUid.get(ssrc) || '';
        }
        if (!uid) {
            const hintMsid = sdpTrackHints.get(rec.trackId) || '';
            if (hintMsid) uid = kookConsumerIdToUid.get(hintMsid) || '';
        }
        if (!uid) {
            const hintCname = sdpTrackHints.get(rec.trackId + ':cname') || '';
            if (hintCname) uid = kookCnameToUid.get(hintCname) || '';
        }
        if (!uid && rec.receiver && typeof rec.receiver.getSynchronizationSources === 'function') {
            try {
                const sources = rec.receiver.getSynchronizationSources();
                if (Array.isArray(sources)) {
                    for (const src of sources) {
                        if (src && src.source !== undefined && src.source !== null) {
                            const hit = kookSsrcToUid.get(String(src.source));
                            if (isKookUserId(hit)) {
                                uid = hit;
                                break;
                            }
                        }
                    }
                }
            } catch (_) {}
        }
        if (!uid && isKookUserId(rec.streamId)) {
            uid = rec.streamId.trim();
        }
        if (isKookUserId(uid) && (!kookSelfUid || uid !== kookSelfUid)) {
            rtcTrackToUid.set(rec.trackId, uid);
            kookVoiceChannelUids.add(uid);
            return uid;
        }
        return '';
    }

    function syncKookTrackUidMappings() {
        if (PLATFORM !== 'kook') return;
        for (const rec of capturedTracks.values()) {
            resolveKookUidForTrack(rec);
        }
    }

    function wrapTrtcLib(lib) {
        if (!lib || (typeof lib !== 'object' && typeof lib !== 'function') || lib.__vvWrapped) return lib;
        if (typeof lib.create === 'function') {
            try {
                const origCreate = lib.create.bind(lib);
                lib.create = function (...args) {
                    const client = origCreate(...args);
                    if (client && (typeof client === 'object' || typeof client === 'function')) {
                        trackedTrtcClients.add(client);
                        if (typeof client.destroy === 'function') {
                            try {
                                const origDestroy = client.destroy;
                                client.destroy = function (...dArgs) {
                                    trackedTrtcClients.delete(client);
                                    return origDestroy.apply(this, dArgs);
                                };
                            } catch (_) {}
                        }
                    }
                    return client;
                };
                try { lib.__vvWrapped = true; } catch (_) {}
            } catch (_) {}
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

    function isTransceiverReceivingAudio(tr, pc = null) {
        if (!tr || tr.stopped) return false;
        const track = tr.receiver && tr.receiver.track;
        if (!track || track.kind !== 'audio' || track.readyState !== 'live') return false;
        if (tr.currentDirection === 'recvonly' || tr.currentDirection === 'sendrecv') {
            return true;
        }
        // During setRemoteDescription(offer) before setLocalDescription(answer), currentDirection is still null.
        // Only accept pending recvonly/sendrecv when in 'have-remote-offer' or already captured, so local addTrack
        // transceivers in 'have-local-offer' are never falsely captured as phantom remote tracks (H-13).
        if (tr.currentDirection === null &&
            (tr.direction === 'recvonly' || tr.direction === 'sendrecv') &&
            ((pc && pc.signalingState === 'have-remote-offer') || capturedTracks.has(track.id))) {
            return true;
        }
        return false;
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
        if (!lib || (typeof lib !== 'object' && typeof lib !== 'function') || lib.__vvWrapped) return lib;
        if (typeof lib.createIrisEventHandler === 'function') {
            try {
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
            } catch (_) {}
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
        syncDiscordTrackUidMappings();
        syncKookTrackUidMappings();
    }

    function shouldPauseTrackWorklet(rec) {
        if (!rec) return true;
        if (!isBridgeAudioActive()) return true;
        if (rec.track && rec.track.muted) return true;
        if (rec.suppressed) {
            if (activeSdkRemoteTrackIds.size > 0 && !activeSdkRemoteTrackIds.has(rec.trackId)) {
                return true;
            }
        }
        return false;
    }

    function syncWorkletPauseState(rec) {
        if (!rec) return;
        const shouldPause = shouldPauseTrackWorklet(rec);
        if (shouldPause) {
            rec.rms = 0;
        }
        if (rec.workletNode) {
            if (rec.workletPaused !== shouldPause) {
                rec.workletPaused = shouldPause;
                try {
                    rec.workletNode.port.postMessage({ cmd: shouldPause ? 'pause' : 'resume' });
                } catch (_) {}
            }
        } else if (rec.scriptNode) {
            rec.workletPaused = shouldPause;
        }
    }

    function syncAllWorkletPauseStates() {
        for (const rec of capturedTracks.values()) {
            syncWorkletPauseState(rec);
        }
    }

    function allocateTrackSlot() {
        for (let tries = 0; tries < 65000; tries++) {
            const slot = nextTrackSlot++;
            if (nextTrackSlot > 65000) nextTrackSlot = 1;
            if (!slotToTrack.has(slot)) {
                return slot;
            }
        }
        return nextTrackSlot;
    }

    function cleanupTrack(trackId, skipStatePush = false) {
        const rec = capturedTracks.get(trackId);
        if (!rec) return;
        capturedTracks.delete(trackId);
        slotToTrack.delete(rec.slot);
        trackParticipantMap.delete(trackId);
        confirmedTrackParticipants.delete(trackId);
        rtcTrackToUid.delete(trackId);
        try {
            if (rec.track) {
                if (rec.onEnded) rec.track.removeEventListener('ended', rec.onEnded);
                if (rec.onMute) rec.track.removeEventListener('mute', rec.onMute);
                if (rec.onUnmute) rec.track.removeEventListener('unmute', rec.onUnmute);
            }
        } catch (_) {}
        try {
            if (rec.workletNode) {
                const port = rec.workletNode.port;
                port.onmessage = null;
                try { port.postMessage({ cmd: 'stop' }); } catch (_) {}
                rec.workletNode.disconnect();
                // Defer port.close() briefly so the AudioWorklet thread drains the stop command before unbinding.
                window.setTimeout(() => {
                    try { port.close(); } catch (_) {}
                }, 50);
            }
            if (rec.scriptNode) {
                rec.scriptNode.onaudioprocess = null;
                rec.scriptNode.disconnect();
            }
            if (rec.sourceNode) {
                rec.sourceNode.disconnect();
            }
        } catch (_) {}
        if (!skipStatePush) {
            pushDomState(true);
        }
    }

    function attachRemoteAudioTrack(track, stream, skipStatePush = false, transceiver = null, pc = null) {
        if (!track || track.kind !== 'audio' || track.readyState === 'ended' || isLocalSenderTrack(track.id)) return;
        if (isKookProbeTrack(track, stream, transceiver)) return;
        const incomingStreamId = stream ? (stream.id || '') : '';
        const existing = capturedTracks.get(track.id);
        if (existing) {
            if (pc && !existing.pc) {
                existing.pc = pc;
            }
            if (incomingStreamId) {
                const existingHasSf = !!extractDiscordSnowflakeFromToken(existing.streamId);
                const incomingHasSf = !!extractDiscordSnowflakeFromToken(incomingStreamId);
                if (!existing.streamId || (incomingHasSf && !existingHasSf)) {
                    existing.streamId = incomingStreamId;
                }
            }
            if (transceiver) {
                if (transceiver.mid !== undefined && transceiver.mid !== null) {
                    existing.mid = String(transceiver.mid);
                }
                if (transceiver.receiver) {
                    existing.receiver = transceiver.receiver;
                }
            }
            if (PLATFORM === 'discord') {
                resolveDiscordUidForTrack(existing);
            } else if (PLATFORM === 'kook') {
                resolveKookUidForTrack(existing);
            }
            return;
        }

        const ctx = getOrCreateAudioContext();
        if (!ctx || ctx.state === 'closed') {
            return;
        }

        const slot = allocateTrackSlot();

        const record = {
            slot: slot,
            trackId: track.id,
            streamId: incomingStreamId,
            mid: transceiver && transceiver.mid !== undefined && transceiver.mid !== null ? String(transceiver.mid) : '',
            receiver: transceiver ? (transceiver.receiver || null) : null,
            pc: pc || null,
            track: track,
            sampleRate: ctx.sampleRate || 48000,
            rms: 0,
            createdAt: Date.now(),
            lastActiveAt: 0,
            lastFrameAt: 0,
            suppressed: false,
            workletPaused: false,
            sourceNode: null,
            workletNode: null,
            scriptNode: null,
            onEnded: null,
            onMute: null,
            onUnmute: null
        };

        capturedTracks.set(track.id, record);
        slotToTrack.set(slot, record);
        if (PLATFORM === 'discord') {
            resolveDiscordUidForTrack(record);
        } else if (PLATFORM === 'kook') {
            resolveKookUidForTrack(record);
        }

        record.onEnded = () => cleanupTrack(track.id);
        record.onMute = () => {
            record.rms = 0;
            syncWorkletPauseState(record);
            pushDomState(false);
        };
        record.onUnmute = () => {
            syncWorkletPauseState(record);
            pushDomState(false);
        };
        track.addEventListener('ended', record.onEnded, { once: true });
        track.addEventListener('mute', record.onMute);
        track.addEventListener('unmute', record.onUnmute);

        const isolatedStream = new MediaStream([track]);
        try {
            const source = ctx.createMediaStreamSource(isolatedStream);
            record.sourceNode = source;

            ensureWorkletLoaded(ctx).then((ok) => {
                if (capturedTracks.get(track.id) !== record) return;
                if (ctx.state === 'closed' || ctx !== sharedAudioCtx) {
                    cleanupTrack(track.id, true);
                    return;
                }
                const sink = silentSinkGain;
                if (ok && typeof AudioWorkletNode !== 'undefined') {
                    try {
                        const startPaused = shouldPauseTrackWorklet(record);
                        const node = new AudioWorkletNode(ctx, 'vv-pcm-extractor', {
                            numberOfInputs: 1,
                            numberOfOutputs: 1,
                            channelCount: 1,
                            channelCountMode: 'explicit',
                            processorOptions: { trackSlot: slot, paused: startPaused }
                        });
                        record.workletPaused = startPaused;
                        node.port.onmessage = (ev) => {
                            const d = ev.data;
                            if (!d || !d.samples) return;
                            const nowMs = Date.now();
                            record.sampleRate = d.sr || record.sampleRate;
                            record.rms = d.rms || 0;
                            record.lastFrameAt = nowMs;
                            if (record.rms > 0.008) {
                                record.lastActiveAt = nowMs;
                            }
                            if (isBridgeAudioActive() && !record.suppressed) {
                                sendAudioFrameBinary(slot, record.sampleRate, new Float32Array(d.samples));
                            }
                            try {
                                node.port.postMessage({ cmd: 'recycle', buffer: d.samples }, [d.samples]);
                            } catch (_) {}
                        };
                        source.connect(node);
                        if (sink) node.connect(sink);
                        record.workletNode = node;
                        syncWorkletPauseState(record);
                        return;
                    } catch (_) {
                        // Fall through to ScriptProcessorNode fallback.
                    }
                }

                if (typeof ctx.createScriptProcessor === 'function') {
                    try {
                        const sp = ctx.createScriptProcessor(512, 1, 1);
                        record.workletPaused = shouldPauseTrackWorklet(record);
                        sp.onaudioprocess = (e) => {
                            if (shouldPauseTrackWorklet(record) || record.suppressed) {
                                record.rms = 0;
                                return;
                            }
                            const inputBuf = e.inputBuffer.getChannelData(0);
                            let sumSq = 0;
                            for (let i = 0; i < inputBuf.length; i++) {
                                sumSq += inputBuf[i] * inputBuf[i];
                            }
                            const nowMs = Date.now();
                            record.lastFrameAt = nowMs;
                            record.rms = Math.sqrt(sumSq / Math.max(1, inputBuf.length));
                            if (record.rms > 0.008) {
                                record.lastActiveAt = nowMs;
                            }
                            record.sampleRate = ctx.sampleRate || 48000;
                            if (isBridgeAudioActive() && !record.suppressed) {
                                sendAudioFrameBinary(slot, record.sampleRate, inputBuf);
                            }
                        };
                        source.connect(sp);
                        if (sink) sp.connect(sink);
                        record.scriptNode = sp;
                        syncWorkletPauseState(record);
                        return;
                    } catch (_) {}
                }

                // Neither AudioWorklet nor ScriptProcessorNode could be attached: clean up shell record so future scans can retry (H-14).
                cleanupTrack(track.id, true);
            });
        } catch (_) {
            cleanupTrack(track.id, true);
            return;
        }

        syncAllMediaElementsMuteState();
        if (!skipStatePush) {
            syncSdkTrackUidMappings();
            pushDomState(true);
        }
    }

    function parseSdpForHints(pc, desc) {
        if (!desc || typeof desc.sdp !== 'string') return;
        const pcMaps = getPcSdpMaps(pc, true);
        const lines = desc.sdp.split(/\r?\n/);
        const sections = [];
        let currentSection = null;
        for (const line of lines) {
            if (line.startsWith('m=')) {
                currentSection = [line];
                sections.push(currentSection);
            } else if (currentSection) {
                currentSection.push(line);
            }
        }

        for (const secLines of sections) {
            const mediaLine = secLines[0] || '';
            const currentMediaKind = mediaLine.slice(2).split(/\s+/)[0] || '';
            let currentMid = '';
            let isInactiveOrRecvOnly = false;
            for (let i = 1; i < secLines.length; i++) {
                const l = secLines[i];
                if (l.startsWith('a=mid:')) {
                    currentMid = l.slice(6).trim();
                } else if (l === 'a=inactive' || l === 'a=recvonly') {
                    isInactiveOrRecvOnly = true;
                }
            }
            if (isInactiveOrRecvOnly) {
                if (pcMaps && currentMid) {
                    pcMaps.midToStreamId.delete(currentMid);
                    pcMaps.midToSsrc.delete(currentMid);
                }
                continue;
            }

            let currentMsid = '';
            for (let i = 1; i < secLines.length; i++) {
                const line = secLines[i];
                if (line.startsWith('a=msid:')) {
                    currentMsid = line.slice(7).trim();
                    const parts = currentMsid.split(/\s+/);
                    if (parts.length >= 2) {
                        setBoundedMap(sdpTrackHints, parts[1], parts[0]);
                    }
                    if (currentMediaKind === 'audio' && currentMid && parts[0]) {
                        if (pcMaps) setBoundedMap(pcMaps.midToStreamId, currentMid, parts[0]);
                        if (PLATFORM === 'discord') {
                            const sfUid = extractDiscordSnowflakeFromToken(parts[0]);
                            const ssrc = extractDiscordSsrcFromToken(parts[0]);
                            if (ssrc && pcMaps) setBoundedMap(pcMaps.midToSsrc, currentMid, ssrc);
                            if (sfUid && ssrc && (!discordSelfUid || sfUid !== discordSelfUid)) {
                                discordSsrcToUid.set(ssrc, sfUid);
                            }
                        }
                    }
                } else if (line.startsWith('a=ssrc:') && line.includes('msid:')) {
                    const m = line.match(/msid:([^\s]+)\s+([^\s]+)/);
                    if (m) {
                        setBoundedMap(sdpTrackHints, m[2], m[1]);
                    }
                    const ssrcMatch = line.match(/^a=ssrc:(\d+)\s+/);
                    if (ssrcMatch && currentMediaKind === 'audio') {
                        if (currentMid && pcMaps) setBoundedMap(pcMaps.midToSsrc, currentMid, ssrcMatch[1]);
                        if (m && m[2]) setBoundedMap(sdpTrackIdToSsrc, m[2], ssrcMatch[1]);
                        if (PLATFORM === 'discord' && m) {
                            const sfUid = extractDiscordSnowflakeFromToken(m[1]);
                            if (sfUid && (!discordSelfUid || sfUid !== discordSelfUid)) {
                                discordSsrcToUid.set(ssrcMatch[1], sfUid);
                            }
                        }
                    }
                } else if (line.startsWith('a=ssrc:') && line.includes('cname:')) {
                    const m = line.match(/cname:([^\s]+)/);
                    if (m && currentMsid) {
                        const parts = currentMsid.split(/\s+/);
                        if (parts[1]) {
                            setBoundedMap(sdpTrackHints, parts[1] + ':cname', m[1]);
                        }
                    }
                    const ssrcMatch = line.match(/^a=ssrc:(\d+)\s+/);
                    if (ssrcMatch && currentMediaKind === 'audio') {
                        if (currentMid && pcMaps) setBoundedMap(pcMaps.midToSsrc, currentMid, ssrcMatch[1]);
                        if (currentMsid) {
                            const parts = currentMsid.split(/\s+/);
                            if (parts[1]) setBoundedMap(sdpTrackIdToSsrc, parts[1], ssrcMatch[1]);
                        }
                        if (PLATFORM === 'discord' && m) {
                            const sfUid = extractDiscordSnowflakeFromToken(m[1]);
                            if (sfUid && (!discordSelfUid || sfUid !== discordSelfUid)) {
                                discordSsrcToUid.set(ssrcMatch[1], sfUid);
                            }
                        }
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
                    if (isKookProbeTrack(track, null, tr)) {
                        if (capturedTracks.has(track.id)) {
                            cleanupTrack(track.id, true);
                        }
                        continue;
                    }
                    if (isTransceiverReceivingAudio(tr, pc) && !isLocalSenderTrack(track.id)) {
                        attachRemoteAudioTrack(track, null, true, tr, pc);
                    } else if (capturedTracks.has(track.id)) {
                        cleanupTrack(track.id, true);
                    }
                }
                return;
            }
            if (typeof pc.getReceivers === 'function') {
                const receivers = pc.getReceivers();
                for (const r of receivers) {
                    if (r && r.track && r.track.kind === 'audio' && r.track.readyState !== 'ended' && !isLocalSenderTrack(r.track.id) && !isKookProbeTrack(r.track, null, null)) {
                        attachRemoteAudioTrack(r.track, null, true, { receiver: r }, pc);
                    }
                }
            }
        } catch (_) {}
    }

    function removePeerConnection(pc) {
        peerConnections.delete(pc);
        pcSdpMaps.delete(pc);
        try {
            if (typeof pc.getReceivers === 'function') {
                for (const r of pc.getReceivers()) {
                    if (r && r.track) cleanupTrack(r.track.id, true);
                }
            }
        } catch (_) {}
        pushDomState(true);
    }

    function ensurePeerConnectionHooked(pc) {
        if (!pc) return;
        if (hookedPeerConnections.has(pc)) {
            if (pc.connectionState !== 'closed' && pc.connectionState !== 'failed' &&
                pc.iceConnectionState !== 'closed' && pc.iceConnectionState !== 'failed') {
                peerConnections.add(pc);
            }
            return;
        }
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
                if (isKookProbeTrack(ev.track, stream, ev.transceiver || null)) return;
                attachRemoteAudioTrack(ev.track, stream, false, ev.transceiver || null, pc);
            });

            const onConnChange = () => {
                if (pc.connectionState === 'closed' || pc.connectionState === 'failed' || pc.iceConnectionState === 'closed' || pc.iceConnectionState === 'failed') {
                    removePeerConnection(pc);
                } else {
                    if (!peerConnections.has(pc)) {
                        peerConnections.add(pc);
                    }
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
            if (cs === 'closed' || cs === 'failed' || ics === 'closed' || ics === 'failed') {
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
                    parseSdpForHints(this, desc);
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
                    const p = origSetLocal.apply(this, args);
                    if (p && typeof p.then === 'function') {
                        p.then(() => {
                            // Only rescan when negotiation completes ('stable') so 'have-local-offer' never captures phantom tracks (H-13).
                            if (this.signalingState === 'stable') {
                                scanPeerConnectionReceivers(this);
                                syncAllMediaElementsMuteState();
                                pushDomState(false);
                            }
                        }).catch(() => {});
                    }
                    return p;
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

        const WrappedRTCPeerConnection = function (...args) {
            const pc = Reflect.construct(NativeRTCPeerConnection, args, new.target || NativeRTCPeerConnection);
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
    // 4. <audio>/<video> + Web Audio (createMediaStreamSource) Mute Control w/ Auto-Restore
    // =========================================================================
    const managedMediaState = new WeakMap();
    const trackedAudioElements = new Set();
    const managedWebAudioGains = new Set(); // { gainNode, stream, hasSeenTrack }
    const streamWebAudioEntries = new WeakMap(); // MediaStream -> Set<pendingEntry>
    let mediaSyncTimer = null;

    const origMutedDesc = (typeof HTMLMediaElement !== 'undefined' && HTMLMediaElement.prototype)
        ? Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'muted')
        : null;

    function getNativeMuted(el) {
        if (origMutedDesc && typeof origMutedDesc.get === 'function') {
            return !!origMutedDesc.get.call(el);
        }
        return !!el.muted;
    }

    function setNativeMuted(el, val) {
        if (origMutedDesc && typeof origMutedDesc.set === 'function') {
            origMutedDesc.set.call(el, !!val);
        } else {
            el.muted = !!val;
        }
    }

    function isMediaAudioTargetElement(el) {
        return !!(el && (el.tagName === 'AUDIO' || el.tagName === 'VIDEO'));
    }

    function allAudioTracksEnded(stream) {
        if (!stream || typeof stream.getAudioTracks !== 'function') return true;
        const tracks = stream.getAudioTracks();
        if (!tracks || tracks.length === 0) return true;
        for (let i = 0; i < tracks.length; i++) {
            if (tracks[i] && tracks[i].readyState !== 'ended') {
                return false;
            }
        }
        return true;
    }

    function isRemoteAudioStream(stream) {
        if (!stream || typeof stream.getAudioTracks !== 'function') return false;
        const tracks = stream.getAudioTracks();
        for (const t of tracks) {
            if (t && (capturedTracks.has(t.id) || activeSdkRemoteTrackIds.has(t.id))) return true;
        }
        for (const pc of peerConnections) {
            try {
                for (const r of pc.getReceivers()) {
                    if (r.track && tracks.includes(r.track)) {
                        if (isKookProbeTrack(r.track, stream, null)) continue;
                        attachRemoteAudioTrack(r.track, stream, false, null, pc);
                        return true;
                    }
                }
            } catch (_) {}
        }
        return false;
    }

    function applyMuteToElement(el) {
        if (!isMediaAudioTargetElement(el)) return;
        const remoteCaptured = isRemoteAudioStream(el.srcObject);
        let st = managedMediaState.get(el);
        if (el.tagName === 'AUDIO' || remoteCaptured || (st && st.weMuted) ||
            (el.srcObject && typeof MediaStream !== 'undefined' && el.srcObject instanceof MediaStream)) {
            trackedAudioElements.add(el);
        }

        const shouldMute = remoteCaptured && isBridgeAudioActive();

        if (shouldMute) {
            if (!st) {
                st = { origMuted: getNativeMuted(el), weMuted: false, boundVolumeGuard: false };
                managedMediaState.set(el, st);
            }
            if (!st.boundVolumeGuard) {
                st.boundVolumeGuard = true;
                try {
                    el.addEventListener('volumechange', () => {
                        const curSt = managedMediaState.get(el);
                        if (isBridgeAudioActive() && isRemoteAudioStream(el.srcObject) && !getNativeMuted(el)) {
                            if (curSt && curSt.weMuted) {
                                curSt.origMuted = false;
                            }
                            setNativeMuted(el, true);
                        }
                    });
                } catch (_) {}
            }
            if (!st.weMuted) {
                st.origMuted = getNativeMuted(el);
                st.weMuted = true;
            }
            if (!getNativeMuted(el)) {
                setNativeMuted(el, true);
            }
        } else if (st && st.weMuted) {
            setNativeMuted(el, st.origMuted);
            st.weMuted = false;
        }
    }

    function syncManagedWebAudioGains() {
        const active = isBridgeAudioActive();
        for (const entry of Array.from(managedWebAudioGains)) {
            if (!entry ||
                !entry.gainNode ||
                (entry.gainNode.context && entry.gainNode.context.state === 'closed')) {
                managedWebAudioGains.delete(entry);
                continue;
            }
            const hasTracks = !!(entry.stream && typeof entry.stream.getAudioTracks === 'function' && entry.stream.getAudioTracks().length > 0);
            if (hasTracks) {
                entry.hasSeenTrack = true;
            }
            if (entry.hasSeenTrack && allAudioTracksEnded(entry.stream)) {
                // Restore unity gain before deleting so a reused MediaStream is never stuck muted (H-16).
                try {
                    if (entry.gainNode.gain.value !== 1.0) {
                        entry.gainNode.gain.value = 1.0;
                    }
                } catch (_) {}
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

    function syncAudioElementsMuteState() {
        const seen = new Set();
        for (const el of Array.from(trackedAudioElements)) {
            if (!el.isConnected && (!el.srcObject || allAudioTracksEnded(el.srcObject))) {
                const st = managedMediaState.get(el);
                if (st && st.weMuted) {
                    try { setNativeMuted(el, st.origMuted); } catch (_) {}
                    st.weMuted = false;
                }
                trackedAudioElements.delete(el);
                continue;
            }
            seen.add(el);
            applyMuteToElement(el);
        }
        if (document) {
            const mediaEls = document.querySelectorAll('audio, video');
            for (const el of mediaEls) {
                if (!seen.has(el)) {
                    applyMuteToElement(el);
                }
            }
        }
    }

    function syncAllMediaElementsMuteState() {
        syncAudioElementsMuteState();
        syncManagedWebAudioGains();
        syncAllWorkletPauseStates();
    }

    function scheduleMediaElementMuteSync() {
        if (mediaSyncTimer !== null) return;
        mediaSyncTimer = window.setTimeout(() => {
            mediaSyncTimer = null;
            syncAllMediaElementsMuteState();
        }, 150);
    }

    function registerStreamWebAudioEntry(stream, entry) {
        if (!stream) return;
        let set = streamWebAudioEntries.get(stream);
        if (!set) {
            set = new Set();
            streamWebAudioEntries.set(stream, set);
        }
        set.add(entry);
    }

    function activateWebAudioMuteGain(entry) {
        if (!entry || !entry.ctx || entry.ctx.state === 'closed') return;
        if (entry.gainEntry) {
            if (entry.connectedToGain) {
                managedWebAudioGains.add(entry.gainEntry);
            }
            return;
        }
        if (typeof entry.ctx.createGain !== 'function') return;
        try {
            const muteGain = entry.ctx.createGain();
            muteGain.gain.value = isBridgeAudioActive() ? 0.0 : 1.0;
            const hadTargets = entry.targets.length > 0;
            if (hadTargets && entry.origDisconnect) {
                try { entry.origDisconnect(); } catch (_) {}
            }
            entry.origConnect(muteGain);
            entry.connectedToGain = true;
            const gainEntry = { gainNode: muteGain, stream: entry.stream, hasSeenTrack: true };
            entry.gainEntry = gainEntry;
            managedWebAudioGains.add(gainEntry);
            if (hadTargets) {
                for (const t of entry.targets) {
                    try { muteGain.connect(t.dest, ...t.rest); } catch (_) {}
                }
                entry.targets.length = 0;
            }
        } catch (_) {}
    }

    // Hook AudioContext.createMediaStreamSource (used by TRTC / Agora Web Audio playback)
    function patchAudioContextProto(Ctx) {
        if (!Ctx || !Ctx.prototype || typeof Ctx.prototype.createMediaStreamSource !== 'function') return;
        const origCreateSource = Ctx.prototype.createMediaStreamSource;
        Ctx.prototype.createMediaStreamSource = function (stream) {
            const srcNode = origCreateSource.call(this, stream);
            if (this.__vvInternalAudioCtx || !stream) {
                return srcNode;
            }

            const remoteNow = isRemoteAudioStream(stream);
            const hasLiveAudioNow = typeof stream.getAudioTracks === 'function' &&
                stream.getAudioTracks().some((t) => t && t.readyState !== 'ended');

            // Never wrap live local/microphone/Krisp streams; only wrap already-remote streams or
            // lazily track currently-empty MediaStreams until addTrack adds a remote track (H-15).
            if (!remoteNow && hasLiveAudioNow) {
                return srcNode;
            }

            if (typeof this.createGain === 'function') {
                try {
                    const origConnect = srcNode.connect.bind(srcNode);
                    const origDisconnect = srcNode.disconnect ? srcNode.disconnect.bind(srcNode) : null;
                    const entry = {
                        ctx: this,
                        stream: stream,
                        origConnect: origConnect,
                        origDisconnect: origDisconnect,
                        targets: [],
                        connectedToGain: false,
                        gainEntry: null
                    };
                    registerStreamWebAudioEntry(stream, entry);

                    if (remoteNow) {
                        activateWebAudioMuteGain(entry);
                    }

                    srcNode.connect = function (dest, ...rest) {
                        if (!entry.gainEntry && isRemoteAudioStream(stream)) {
                            activateWebAudioMuteGain(entry);
                        }
                        if (entry.gainEntry) {
                            const muteGain = entry.gainEntry.gainNode;
                            if (!entry.connectedToGain) {
                                try {
                                    origConnect(muteGain);
                                    entry.connectedToGain = true;
                                    managedWebAudioGains.add(entry.gainEntry);
                                    muteGain.gain.value = isBridgeAudioActive() ? 0.0 : 1.0;
                                } catch (_) {}
                            }
                            return muteGain.connect(dest, ...rest);
                        }
                        if (entry.targets.length < 16) {
                            entry.targets.push({ dest: dest, rest: rest });
                        }
                        return origConnect(dest, ...rest);
                    };

                    if (origDisconnect) {
                        srcNode.disconnect = function (...args) {
                            if (entry.gainEntry) {
                                const muteGain = entry.gainEntry.gainNode;
                                if (args.length === 0) {
                                    entry.connectedToGain = false;
                                    try { muteGain.gain.value = 1.0; } catch (_) {}
                                    managedWebAudioGains.delete(entry.gainEntry);
                                    try { origDisconnect(); } catch (_) {}
                                }
                                try { muteGain.disconnect(...args); } catch (_) {}
                                return;
                            }
                            if (args.length === 0) {
                                entry.targets.length = 0;
                            } else {
                                entry.targets = entry.targets.filter((t) => t.dest !== args[0]);
                            }
                            return origDisconnect(...args);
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

    // Hook MediaStream.prototype.addTrack / removeTrack so reused or initially-empty streams
    // trigger mute sync & lazy WebAudio gain splicing when remote audio tracks arrive (H-15).
    if (typeof MediaStream !== 'undefined' && MediaStream.prototype) {
        try {
            const origStreamAddTrack = MediaStream.prototype.addTrack;
            if (typeof origStreamAddTrack === 'function') {
                MediaStream.prototype.addTrack = function (track) {
                    const res = origStreamAddTrack.call(this, track);
                    try {
                        if (track && track.kind === 'audio') {
                            if (isRemoteAudioStream(this)) {
                                const entries = streamWebAudioEntries.get(this);
                                if (entries) {
                                    for (const entry of Array.from(entries)) {
                                        if (!entry || !entry.ctx || entry.ctx.state === 'closed') {
                                            entries.delete(entry);
                                            continue;
                                        }
                                        activateWebAudioMuteGain(entry);
                                    }
                                }
                                syncAllMediaElementsMuteState();
                            }
                        }
                    } catch (_) {}
                    return res;
                };
            }
            const origStreamRemoveTrack = MediaStream.prototype.removeTrack;
            if (typeof origStreamRemoveTrack === 'function') {
                MediaStream.prototype.removeTrack = function (track) {
                    const res = origStreamRemoveTrack.call(this, track);
                    try {
                        if (track && track.kind === 'audio') {
                            scheduleMediaElementMuteSync();
                        }
                    } catch (_) {}
                    return res;
                };
            }
        } catch (_) {}
    }

    // Intercept HTMLMediaElement.prototype.muted setter so page writes update st.origMuted while weMuted is active (H-16).
    if (origMutedDesc && typeof origMutedDesc.get === 'function' && typeof origMutedDesc.set === 'function') {
        try {
            Object.defineProperty(HTMLMediaElement.prototype, 'muted', {
                configurable: true,
                enumerable: origMutedDesc.enumerable,
                get: function () {
                    return origMutedDesc.get.call(this);
                },
                set: function (val) {
                    const boolVal = !!val;
                    const st = managedMediaState.get(this);
                    if (st && st.weMuted && isBridgeAudioActive() && isRemoteAudioStream(this.srcObject)) {
                        st.origMuted = boolVal;
                        if (!origMutedDesc.get.call(this)) {
                            origMutedDesc.set.call(this, true);
                        }
                        return;
                    }
                    if (st && st.weMuted) {
                        st.origMuted = boolVal;
                        st.weMuted = false;
                    }
                    origMutedDesc.set.call(this, boolVal);
                }
            });
        } catch (_) {}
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
                    if (isMediaAudioTargetElement(this)) {
                        applyMuteToElement(this);
                    }
                }
            });
        }
    } catch (_) {}

    const origPlay = HTMLMediaElement.prototype.play;
    if (typeof origPlay === 'function') {
        HTMLMediaElement.prototype.play = function (...args) {
            if (isMediaAudioTargetElement(this)) {
                applyMuteToElement(this);
            }
            return origPlay.apply(this, args);
        };
    }

    function mutationContainsAudio(mutations) {
        for (let i = 0; i < mutations.length; i++) {
            const added = mutations[i].addedNodes;
            if (!added || added.length === 0) continue;
            for (let j = 0; j < added.length; j++) {
                const n = added[j];
                if (!n || n.nodeType !== 1) continue;
                if (n.nodeName === 'AUDIO' || n.nodeName === 'VIDEO') return true;
                if (n.childElementCount > 0 && n.querySelector && n.querySelector('audio, video')) return true;
            }
        }
        return false;
    }

    const domObserver = new MutationObserver((mutations) => {
        if (mutationContainsAudio(mutations)) {
            scheduleMediaElementMuteSync();
        }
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
        const firstSet = userIdAliases.get(ids[0]);
        if (firstSet && ids.every((id) => firstSet.has(id))) return;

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
        while (userIdAliases.size > 3000) {
            const firstKey = userIdAliases.keys().next().value;
            if (firstKey === undefined) break;
            userIdAliases.delete(firstKey);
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
        const hasSpecificUserKeys = ('uid' in obj || 'user_id' in obj || 'global_name' in obj || 'cid' in obj || 'userAccount' in obj || 'userCommonId' in obj || 'commonId' in obj || 'person' in obj || 'personRole' in obj || 'personType' in obj || 'rtcUid' in obj || 'nickname' in obj || 'nickName' in obj || 'nick' in obj || 'username' in obj || 'userName' in obj || 'peerId' in obj || 'displayName' in obj || 'personName' in obj || 'remarkName' in obj || 'discriminator' in obj);
        const hasAvatarKeys = ('avatar' in obj || 'avatarUrl' in obj || 'headUrl' in obj || 'headImg' in obj || 'headImage' in obj || 'portrait' in obj || 'faceUrl' in obj || 'avatarURL' in obj);
        if (!hasSpecificUserKeys && !hasAvatarKeys) return;
        if (hasContainerKeys && !hasSpecificUserKeys) return;

        const rawIdFields = hasContainerKeys
            ? [
                obj.userCommonId, obj.commonId, obj.rtcUid, obj.uid, obj.user_id,
                obj.userId, obj.peerId, obj.person, obj.personId, obj.memberId,
                obj.userAccount, obj.uniqueId
            ]
            : [
                obj.userCommonId, obj.commonId, obj.rtcUid, obj.uid, obj.user_id,
                obj.userId, obj.peerId, obj.person, obj.personId, obj.memberId, obj.pid, obj.id,
                obj.cid, obj.userAccount, obj.uniqueId
            ];
        if (!hasContainerKeys && typeof parentKey === 'string' && (isNumericId(parentKey) || isHexUid(parentKey) || isDiscordSnowflake(parentKey))) {
            rawIdFields.push(parentKey);
        }

        const ids = [];
        let snowflakeId = '';
        for (const rawId of rawIdFields) {
            if (rawId === undefined || rawId === null) continue;
            const idStr = String(rawId).trim();
            if (!snowflakeId && isDiscordSnowflake(idStr)) {
                snowflakeId = idStr;
            }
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
            obj.nickname ?? obj.nickName ?? obj.nick ?? obj.global_name ?? obj.displayName ?? obj.username ?? obj.userName ?? obj.personName ?? obj.remarkName ?? obj.name
        );
        let avatarStr = normalizeAvatarCandidate(
            obj.avatar ?? obj.avatarUrl ?? obj.headUrl ?? obj.headImg ?? obj.headImage ?? obj.portrait ?? obj.faceUrl ?? obj.avatarURL
        );
        if (!avatarStr && PLATFORM === 'discord' && snowflakeId && typeof obj.avatar === 'string' && /^[a-f0-9_]{16,64}$/i.test(obj.avatar.trim())) {
            const hash = obj.avatar.trim();
            const ext = hash.startsWith('a_') ? 'gif' : 'png';
            avatarStr = 'https://cdn.discordapp.com/avatars/' + snowflakeId + '/' + hash + '.' + ext + '?size=128';
        }

        linkUserAliases(ids);
        if (!nameStr && !avatarStr) return;

        for (const idStr of ids) {
            upsertNetworkUserEntry(idStr, nameStr, avatarStr, false);
        }
    }

    function walkJsonForUsers(node, depth, parentKey, budget) {
        if (!node || typeof node !== 'object' || depth > 10) return;
        if (!budget) budget = { left: 1500 };
        if (budget.left <= 0) return;
        budget.left--;

        if (Array.isArray(node)) {
            const limit = Math.min(node.length, 300);
            for (let i = 0; i < limit && budget.left > 0; i++) {
                walkJsonForUsers(node[i], depth + 1, '', budget);
            }
            return;
        }
        recordNetworkUserCandidate(node, parentKey);
        const keys = Object.keys(node);
        const keyLimit = Math.min(keys.length, 400);
        for (let i = 0; i < keyLimit && budget.left > 0; i++) {
            const k = keys[i];
            const val = node[k];
            if (typeof val === 'string') {
                if (depth < 8 && val.length >= 2 && val.length <= 768 * 1024 && (val[0] === '{' || val[0] === '[')) {
                    ingestJsonTextSafe(val, depth + 1, budget);
                } else if ((isNumericId(k) && isHexUid(val)) || (isHexUid(k) && isNumericId(val))) {
                    linkUserAliases([...expandIdVariants(k), ...expandIdVariants(val)]);
                } else if (isHexUid(k) && !isHexUid(val) && !isNumericId(val)) {
                    const nick = normalizeNameCandidate(val);
                    if (nick) {
                        upsertNetworkUserEntry(k, nick, '', true);
                    }
                }
            } else if (val && typeof val === 'object') {
                walkJsonForUsers(val, depth + 1, k, budget);
            }
        }
    }

    function ingestJsonTextSafe(text, depth = 0, budget = null) {
        if (depth > 8 || typeof text !== 'string' || text.length < 2 || text.length > 768 * 1024) return;
        const t = text.trim();
        if (!(t.startsWith('{') || t.startsWith('['))) return;
        try {
            walkJsonForUsers(JSON.parse(t), depth, '', budget);
        } catch (_) {}
    }

    const utf8Decoder = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8') : null;
    let oopzSelfUid = '';
    let oopzEnteredChannelId = '';
    const oopzChannelMembers = new Map(); // channelId string -> Set<uid string>
    let fetchApiHits = 0;
    let fetchJsonHits = 0;
    let quickPushTimer = null;

    function normalizeOopzChannelId(ch) {
        if (typeof ch !== 'string' && typeof ch !== 'number') return '';
        let s = String(ch).trim();
        if (!s) return '';
        s = s.replace(/_[a-z]$/i, '');
        return s;
    }

    function scheduleQuickStatePush() {
        if (!capturedTracks || capturedTracks.size === 0 || quickPushTimer !== null) return;
        try {
            quickPushTimer = window.setTimeout(() => {
                quickPushTimer = null;
                pushDomState(false);
            }, 50);
        } catch (_) {}
    }

    function addChannelMemberUid(channelId, uid, targetMap = oopzChannelMembers) {
        if (!channelId || !uid) return;
        const ch = normalizeOopzChannelId(channelId);
        const u = String(uid).trim();
        if (ch.length < 4 || !isHexUid(u)) return;
        let set = targetMap.get(ch);
        if (!set) {
            set = new Set();
            targetMap.set(ch, set);
            if (targetMap === oopzChannelMembers && oopzChannelMembers.size > 120) {
                const firstKey = oopzChannelMembers.keys().next().value;
                if (firstKey !== undefined) oopzChannelMembers.delete(firstKey);
            }
        }
        set.add(u);
    }

    function walkChannelMembersContainer(node, depth, currentChannelId, targetMap = oopzChannelMembers) {
        if (!node || typeof node !== 'object' || depth > 5) return;
        if (Array.isArray(node)) {
            for (let i = 0; i < Math.min(node.length, 300); i++) {
                const item = node[i];
                if (typeof item === 'string' && isHexUid(item) && currentChannelId) {
                    addChannelMemberUid(currentChannelId, item, targetMap);
                } else if (item && typeof item === 'object') {
                    walkChannelMembersContainer(item, depth + 1, currentChannelId, targetMap);
                }
            }
            return;
        }

        const ownCh = node.channelId ?? node.channel ?? (typeof node.id === 'string' && node.id.length >= 6 && !isHexUid(node.id) ? node.id : null);
        const chContext = (ownCh && typeof ownCh === 'string') ? normalizeOopzChannelId(ownCh) : currentChannelId;
        const memberUid = node.uid ?? node.person ?? node.userId;
        if (chContext && typeof memberUid === 'string' && isHexUid(memberUid)) {
            addChannelMemberUid(chContext, memberUid, targetMap);
        }

        const keys = Object.keys(node);
        for (let i = 0; i < Math.min(keys.length, 300); i++) {
            const k = keys[i];
            const val = node[k];
            if (!val || typeof val !== 'object') continue;
            const nextCh = (Array.isArray(val) && k.length >= 6 && !/^(members|memberList|voiceMembers|persons|users|channels|groups|data|list)$/i.test(k))
                ? normalizeOopzChannelId(k)
                : chContext;
            walkChannelMembersContainer(val, depth + 1, nextCh, targetMap);
        }
    }

    function extractChannelMembersFromApi(url, parsed) {
        if (!parsed || typeof parsed !== 'object') return;
        const u = (url || '').toLowerCase();
        try {
            if (PLATFORM === 'kook') {
                if (u.includes('user/user-state')) {
                    const userObj = parsed.user || (parsed.data && parsed.data.user);
                    if (userObj && typeof userObj === 'object') {
                        const suid = String(userObj.id || '').trim();
                        const sname = normalizeNameCandidate(userObj.nickname ?? userObj.username ?? userObj.displayName);
                        const savatar = normalizeAvatarCandidate(userObj.avatar);
                        if (isKookUserId(suid)) {
                            kookSelfUid = suid;
                            if (sname) kookSelfName = sname;
                            upsertNetworkUserEntry(suid, sname, savatar, false);
                        }
                    }
                }
                if (u.includes('channels/token/')) {
                    const chMatch = String(url || '').match(/channels\/token\/(\d{4,24})/i);
                    if (chMatch && chMatch[1]) {
                        kookCurrentChannelId = chMatch[1];
                    }
                    const gwUrl = parsed.gateway_url || (parsed.data && parsed.data.gateway_url) || '';
                    if (typeof gwUrl === 'string' && gwUrl) {
                        try {
                            const parsedGw = new URL(gwUrl);
                            const rid = parsedGw.searchParams.get('roomId') || '';
                            const pid = parsedGw.searchParams.get('peerId') || '';
                            if (rid) kookCurrentChannelId = rid;
                            if (isKookUserId(pid)) kookSelfUid = pid;
                        } catch (_) {}
                    }
                }
                if (u.includes('team/channel-options')) {
                    const d = (parsed.data && typeof parsed.data === 'object') ? parsed.data : parsed;
                    if (d.current_channel_id) {
                        kookCurrentChannelId = String(d.current_channel_id).trim();
                    }
                    if (Array.isArray(d.items) && kookCurrentChannelId) {
                        for (const item of d.items) {
                            if (item && String(item.channel_id || '') === kookCurrentChannelId && item.name) {
                                kookCurrentChannelName = String(item.name).trim();
                                break;
                            }
                        }
                    }
                }
            }
            if (u.includes('persondetail') && parsed.data && isHexUid(parsed.data.uid)) {
                oopzSelfUid = parsed.data.uid;
            }
            if (u.includes('channel/enter') && parsed.data && typeof parsed.data === 'object') {
                const ch = normalizeOopzChannelId(parsed.data.channelId ?? parsed.data.channel);
                if (ch.length >= 4) {
                    oopzEnteredChannelId = ch;
                }
            }
            if (u.includes('membersbychannels')) {
                // Replace each channel's member set on fresh snapshot so departed users are pruned (L-09).
                const freshByChannel = new Map();
                walkChannelMembersContainer(parsed.data || parsed, 0, '', freshByChannel);
                for (const [ch, freshSet] of freshByChannel.entries()) {
                    oopzChannelMembers.set(ch, freshSet);
                    while (oopzChannelMembers.size > 120) {
                        const firstKey = oopzChannelMembers.keys().next().value;
                        if (firstKey === undefined) break;
                        oopzChannelMembers.delete(firstKey);
                    }
                }
            } else if (u.includes('detail/v1/channels')) {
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
                                let checkedHeader = false;
                                let abortedTap = false;
                                reader.read = function (...readArgs) {
                                    return origRead(...readArgs).then((res) => {
                                        try {
                                            if (abortedTap) return res;
                                            if (res && res.value && res.value.byteLength > 0) {
                                                const bytes = res.value instanceof Uint8Array
                                                    ? res.value
                                                    : (ArrayBuffer.isView(res.value)
                                                        ? new Uint8Array(res.value.buffer, res.value.byteOffset, res.value.byteLength)
                                                        : new Uint8Array(res.value));
                                                if (!checkedHeader) {
                                                    let i = 0;
                                                    while (i < bytes.length && i < 32) {
                                                        const b = bytes[i];
                                                        if (b === 0x20 || b === 0x09 || b === 0x0A || b === 0x0D) {
                                                            i++;
                                                            continue;
                                                        }
                                                        break;
                                                    }
                                                    if (i < bytes.length) {
                                                        checkedHeader = true;
                                                        if (bytes[i] !== 0x7B && bytes[i] !== 0x5B) {
                                                            abortedTap = true;
                                                            chunks.length = 0;
                                                            return res;
                                                        }
                                                    }
                                                }
                                                if (totalBytes + bytes.byteLength > 1024 * 1024) {
                                                    abortedTap = true;
                                                    chunks.length = 0;
                                                    return res;
                                                }
                                                chunks.push(bytes.slice());
                                                totalBytes += bytes.byteLength;
                                            }
                                            if (res && res.done) {
                                                if (!tapped && totalBytes > 0) {
                                                    tapped = true;
                                                    const merged = new Uint8Array(totalBytes);
                                                    let offset = 0;
                                                    for (const c of chunks) {
                                                        merged.set(c, offset);
                                                        offset += c.byteLength;
                                                    }
                                                    ingestApiResponseBuffer(finalUrl, merged.buffer);
                                                }
                                                chunks.length = 0;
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
                }, { once: true });
            } catch (_) {}
            return origSend.apply(this, args);
        };
    }

    function parseDiscordVoiceGatewayFrame(parsed, sockState = null) {
        if (!parsed || typeof parsed !== 'object') return;
        const op = parsed.op;
        const d = parsed.d;
        if (!d || typeof d !== 'object') return;

        discordVoiceGatewayHits++;
        if (op === 5 && isDiscordSnowflake(String(d.user_id || ''))) {
            const uid = String(d.user_id);
            const speaking = !!d.speaking;
            discordUidSpeaking.set(uid, speaking);
            if (!discordSelfUid || uid !== discordSelfUid) {
                discordVoiceChannelUids.add(uid);
                if (sockState) sockState.uids.add(uid);
                if (d.ssrc !== undefined && d.ssrc !== null && Number(d.ssrc) > 0) {
                    const ssrcStr = String(d.ssrc);
                    discordSsrcToUid.set(ssrcStr, uid);
                    if (sockState) sockState.ssrcs.add(ssrcStr);
                }
                syncDiscordTrackUidMappings();
            }
            scheduleQuickStatePush();
        } else if (op === 11 && Array.isArray(d.user_ids)) {
            for (const rawUid of d.user_ids) {
                const uid = String(rawUid || '');
                if (isDiscordSnowflake(uid) && (!discordSelfUid || uid !== discordSelfUid)) {
                    discordVoiceChannelUids.add(uid);
                    if (sockState) sockState.uids.add(uid);
                }
            }
            scheduleQuickStatePush();
        } else if (op === 12 && isDiscordSnowflake(String(d.user_id || ''))) {
            const uid = String(d.user_id);
            if (!discordSelfUid || uid !== discordSelfUid) {
                discordVoiceChannelUids.add(uid);
                if (sockState) sockState.uids.add(uid);
                if (d.audio_ssrc !== undefined && d.audio_ssrc !== null && Number(d.audio_ssrc) > 0) {
                    const ssrcStr = String(d.audio_ssrc);
                    discordSsrcToUid.set(ssrcStr, uid);
                    if (sockState) sockState.ssrcs.add(ssrcStr);
                    syncDiscordTrackUidMappings();
                }
                scheduleQuickStatePush();
            }
        } else if (op === 13 && isDiscordSnowflake(String(d.user_id || ''))) {
            const uid = String(d.user_id);
            if (sockState) sockState.uids.delete(uid);
            // Only remove uid from voice channel if no other open Discord voice socket still tracks it.
            let trackedElsewhere = false;
            for (const [otherSock, otherState] of activeDiscordVoiceSockets.entries()) {
                if (otherState !== sockState && otherSock.readyState === NativeWebSocket.OPEN && otherState.uids.has(uid)) {
                    trackedElsewhere = true;
                    break;
                }
            }
            if (!trackedElsewhere) {
                discordVoiceChannelUids.delete(uid);
                discordUidSpeaking.delete(uid);
                for (const [ssrc, mappedUid] of Array.from(discordSsrcToUid.entries())) {
                    if (mappedUid === uid) discordSsrcToUid.delete(ssrc);
                }
            }
            scheduleQuickStatePush();
        } else if ((op === 18 || op === 20) && isDiscordSnowflake(String(d.user_id || ''))) {
            const uid = String(d.user_id);
            if (!discordSelfUid || uid !== discordSelfUid) {
                discordVoiceChannelUids.add(uid);
                if (sockState) sockState.uids.add(uid);
            }
        }
    }

    function ingestKookPeerObject(peerObj, isSelfHint = false, sockState = null) {
        if (!peerObj || typeof peerObj !== 'object') return;
        const uid = String(peerObj.peerId ?? peerObj.id ?? peerObj.userId ?? peerObj.user_id ?? '').trim();
        if (!isKookUserId(uid)) return;
        const name = normalizeNameCandidate(peerObj.displayName ?? peerObj.nickname ?? peerObj.username ?? peerObj.name);
        const avatar = normalizeAvatarCandidate(peerObj.avatar);
        if (name || avatar) {
            upsertNetworkUserEntry(uid, name, avatar, false);
        }
        if (isSelfHint || (kookSelfUid && uid === kookSelfUid)) {
            if (!kookSelfUid) kookSelfUid = uid;
            if (name) kookSelfName = name;
        } else {
            kookVoiceChannelUids.add(uid);
            if (sockState) sockState.uids.add(uid);
        }
        if (peerObj.roomId) {
            const rid = String(peerObj.roomId).trim();
            if (rid) {
                if (sockState) sockState.roomId = rid;
                if (kookCurrentChannelId && kookCurrentChannelId !== rid) {
                    kookCurrentChannelName = '';
                }
                kookCurrentChannelId = rid;
            }
        }
    }

    function deleteKookMappingsForPeer(uid, sockState = null) {
        if (sockState) sockState.uids.delete(uid);
        let trackedElsewhere = false;
        for (const [otherSock, otherState] of activeKookVoiceSockets.entries()) {
            if (otherState !== sockState && otherSock.readyState === NativeWebSocket.OPEN && otherState.uids.has(uid)) {
                trackedElsewhere = true;
                break;
            }
        }
        if (trackedElsewhere) return;

        kookVoiceChannelUids.delete(uid);
        kookUidSpeaking.delete(uid);
        for (const [ssrc, mappedUid] of Array.from(kookSsrcToUid.entries())) {
            if (mappedUid === uid) kookSsrcToUid.delete(ssrc);
        }
        for (const [mid, mappedUid] of Array.from(kookMidToUid.entries())) {
            if (mappedUid === uid) kookMidToUid.delete(mid);
        }
        for (const [cid, mappedUid] of Array.from(kookConsumerIdToUid.entries())) {
            if (mappedUid === uid) kookConsumerIdToUid.delete(cid);
        }
        for (const [cname, mappedUid] of Array.from(kookCnameToUid.entries())) {
            if (mappedUid === uid) kookCnameToUid.delete(cname);
        }
    }

    function cleanupKookSocketExclusiveState(closedState) {
        if (!closedState) return;
        const ownedElsewhere = (field, val) => {
            for (const otherState of activeKookVoiceSockets.values()) {
                if (otherState !== closedState && otherState[field] && otherState[field].has(val)) {
                    return true;
                }
            }
            return false;
        };
        for (const ssrc of closedState.ssrcs) {
            if (!ownedElsewhere('ssrcs', ssrc)) kookSsrcToUid.delete(ssrc);
        }
        for (const mid of closedState.mids) {
            if (!ownedElsewhere('mids', mid)) kookMidToUid.delete(mid);
        }
        for (const cid of closedState.consumerIds) {
            if (!ownedElsewhere('consumerIds', cid)) kookConsumerIdToUid.delete(cid);
        }
        for (const cname of closedState.cnames) {
            if (!ownedElsewhere('cnames', cname)) kookCnameToUid.delete(cname);
        }
        for (const uid of closedState.uids) {
            if (!ownedElsewhere('uids', uid)) {
                kookVoiceChannelUids.delete(uid);
                kookUidSpeaking.delete(uid);
            }
        }
        closedState.ssrcs.clear();
        closedState.mids.clear();
        closedState.consumerIds.clear();
        closedState.cnames.clear();
        closedState.uids.clear();
    }

    function parseKookVoiceGatewayFrame(parsed, sock = null, sockState = null) {
        if (!parsed || typeof parsed !== 'object') return;
        kookVoiceGatewayHits++;

        if (parsed.response === true && parsed.ok === true && parsed.data && typeof parsed.data === 'object') {
            const d = parsed.data;
            if (sock && activeKookVoiceSockets.has(sock) && (Array.isArray(d.peers) || (d.room && d.room.roomId))) {
                activeKookVoiceWs = sock;
            }
            if (d.peerId !== undefined && d.peerId !== null) {
                const pid = String(d.peerId).trim();
                if (isKookUserId(pid)) {
                    kookSelfUid = pid;
                }
            }
            if (d.room && typeof d.room === 'object' && d.room.roomId) {
                const rid = String(d.room.roomId).trim();
                if (rid) {
                    if (sockState) sockState.roomId = rid;
                    if (kookCurrentChannelId && kookCurrentChannelId !== rid) {
                        kookCurrentChannelName = '';
                    }
                    kookCurrentChannelId = rid;
                }
            }
            if (d.peer && typeof d.peer === 'object') {
                ingestKookPeerObject(d.peer, true, sockState);
            }
            if (Array.isArray(d.peers)) {
                for (const p of d.peers) {
                    ingestKookPeerObject(p, false, sockState);
                }
            }
            syncKookTrackUidMappings();
            scheduleQuickStatePush();
            return;
        }

        const method = parsed.method || '';
        const d = parsed.data;
        if (!method || !d || typeof d !== 'object') return;

        if (method === 'newConsumer') {
            const appData = (d.appData && typeof d.appData === 'object') ? d.appData : {};
            const consumerId = String(d.id || '').trim();
            const producerId = String(d.producerId || '').trim();
            if (appData.recvDtlsProbe || /quickjoin-recv-probe/i.test(consumerId) || /quickjoin-recv-probe/i.test(producerId) || d.kind !== 'audio') {
                return;
            }
            if (sock && activeKookVoiceSockets.has(sock)) {
                activeKookVoiceWs = sock;
            }
            const peerId = String(d.peerId || '').trim();
            const peerInfo = d.peerInfo || appData.peerInfo;
            if (peerInfo && typeof peerInfo === 'object') {
                ingestKookPeerObject(Object.assign({}, peerInfo, { peerId: peerInfo.peerId || peerId }), false, sockState);
            }
            if (isKookUserId(peerId) && (!kookSelfUid || peerId !== kookSelfUid)) {
                kookVoiceChannelUids.add(peerId);
                if (sockState) sockState.uids.add(peerId);
                if (consumerId) {
                    kookConsumerIdToUid.set(consumerId, peerId);
                    if (sockState) sockState.consumerIds.add(consumerId);
                }
                if (producerId) {
                    kookConsumerIdToUid.set(producerId, peerId);
                    if (sockState) sockState.consumerIds.add(producerId);
                }
                const rtp = (d.rtpParameters && typeof d.rtpParameters === 'object') ? d.rtpParameters : {};
                if (rtp.mid !== undefined && rtp.mid !== null && String(rtp.mid) !== 'qjp') {
                    const midStr = String(rtp.mid);
                    kookMidToUid.set(midStr, peerId);
                    if (sockState) sockState.mids.add(midStr);
                }
                if (Array.isArray(rtp.encodings)) {
                    for (const enc of rtp.encodings) {
                        if (enc && enc.ssrc !== undefined && enc.ssrc !== null && Number(enc.ssrc) > 0) {
                            const ssrcStr = String(enc.ssrc);
                            kookSsrcToUid.set(ssrcStr, peerId);
                            if (sockState) sockState.ssrcs.add(ssrcStr);
                        }
                    }
                }
                if (rtp.rtcp && rtp.rtcp.cname && !/quickjoin-recv-probe/i.test(String(rtp.rtcp.cname))) {
                    const cnameStr = String(rtp.rtcp.cname);
                    kookCnameToUid.set(cnameStr, peerId);
                    if (sockState) sockState.cnames.add(cnameStr);
                }
                syncKookTrackUidMappings();
                scheduleQuickStatePush();
            }
        } else if (method === 'newPeer') {
            ingestKookPeerObject(d, false, sockState);
            scheduleQuickStatePush();
        } else if (method === 'peerClosed') {
            const pid = String(d.peerId || '').trim();
            if (isKookUserId(pid)) {
                deleteKookMappingsForPeer(pid, sockState);
                scheduleQuickStatePush();
            }
        } else if (method === 'consumerClosed') {
            const cid = String(d.consumerId || '').trim();
            if (cid) {
                if (sockState) sockState.consumerIds.delete(cid);
                kookConsumerIdToUid.delete(cid);
                scheduleQuickStatePush();
            }
        } else if (method === 'consumerPaused') {
            const pid = String(d.peerId || '').trim();
            if (isKookUserId(pid)) {
                kookUidSpeaking.set(pid, false);
                scheduleQuickStatePush();
            }
        } else if (method === 'active-speaker') {
            const pid = String(d.peerId || '').trim();
            if (isKookUserId(pid)) {
                kookUidSpeaking.set(pid, true);
                scheduleQuickStatePush();
            }
        } else if (method === 'disconnect') {
            // Only reset the full KOOK voice room when no other live KOOK voice socket exists (M-14).
            if (activeKookVoiceSockets.size <= 1) {
                resetKookVoiceRoomState();
            } else {
                cleanupKookSocketExclusiveState(sockState);
            }
            scheduleQuickStatePush();
        }
    }

    if (typeof NativeWebSocket === 'function') {
        try {
            const WrappedPageWebSocket = function (...args) {
                const sock = Reflect.construct(NativeWebSocket, args, new.target || NativeWebSocket);
                const url = args[0];
                try {
                    const urlStr = String(url || '');
                    if (!/^wss?:\/\/(127\.0\.0\.1|localhost):41957\b/i.test(urlStr)) {
                        const isDiscordVoiceWs = PLATFORM === 'discord' && /discord\.media/i.test(urlStr);
                        const isKookVoiceWs = PLATFORM === 'kook' && /(kaiheila\.cn|kookapp\.cn)/i.test(urlStr) && /\/gateway\/v\d+/i.test(urlStr);
                        let discordSockState = null;
                        let kookSockState = null;
                        if (isDiscordVoiceWs) {
                            // Prune only fully CLOSED sockets so CLOSING sockets still clean up via their own close event.
                            for (const [existingSock] of Array.from(activeDiscordVoiceSockets.entries())) {
                                if (existingSock.readyState === NativeWebSocket.CLOSED) {
                                    activeDiscordVoiceSockets.delete(existingSock);
                                }
                            }
                            const hadOtherOpenSocket = activeDiscordVoiceSockets.size > 0;
                            discordSockState = { ssrcs: new Set(), uids: new Set() };
                            activeDiscordVoiceSockets.set(sock, discordSockState);
                            if (!hadOtherOpenSocket) {
                                activeDiscordVoiceWs = sock;
                                discordSsrcToUid.clear();
                                discordUidSpeaking.clear();
                                discordVoiceChannelUids.clear();
                            }
                            const origSockSend = sock.send;
                            if (typeof origSockSend === 'function') {
                                sock.send = function (payload) {
                                    try {
                                        if (typeof payload === 'string' && payload.length < 16384 && payload[0] === '{') {
                                            const parsedOut = JSON.parse(payload);
                                            if (parsedOut && parsedOut.op === 0 && parsedOut.d && isDiscordSnowflake(String(parsedOut.d.user_id || ''))) {
                                                discordSelfUid = String(parsedOut.d.user_id);
                                            }
                                        }
                                    } catch (_) {}
                                    return origSockSend.apply(this, arguments);
                                };
                            }
                            sock.addEventListener('close', () => {
                                const closedState = activeDiscordVoiceSockets.get(sock) || discordSockState;
                                activeDiscordVoiceSockets.delete(sock);
                                // Clean up any other fully closed sockets
                                for (const [otherSock] of Array.from(activeDiscordVoiceSockets.entries())) {
                                    if (otherSock.readyState === NativeWebSocket.CLOSED) {
                                        activeDiscordVoiceSockets.delete(otherSock);
                                    }
                                }
                                if (activeDiscordVoiceSockets.size === 0) {
                                    activeDiscordVoiceWs = null;
                                    discordSsrcToUid.clear();
                                    discordUidSpeaking.clear();
                                    discordVoiceChannelUids.clear();
                                    scheduleQuickStatePush();
                                } else {
                                    if (activeDiscordVoiceWs === sock) {
                                        activeDiscordVoiceWs = activeDiscordVoiceSockets.keys().next().value || null;
                                    }
                                    // Remove SSRCs and UIDs belonging exclusively to the closed secondary/stream socket.
                                    if (closedState) {
                                        for (const ssrc of closedState.ssrcs) {
                                            let stillOwned = false;
                                            for (const otherState of activeDiscordVoiceSockets.values()) {
                                                if (otherState.ssrcs.has(ssrc)) {
                                                    stillOwned = true;
                                                    break;
                                                }
                                            }
                                            if (!stillOwned) {
                                                discordSsrcToUid.delete(ssrc);
                                            }
                                        }
                                        for (const uid of closedState.uids) {
                                            let stillOwned = false;
                                            for (const otherState of activeDiscordVoiceSockets.values()) {
                                                if (otherState.uids.has(uid)) {
                                                    stillOwned = true;
                                                    break;
                                                }
                                            }
                                            if (!stillOwned) {
                                                discordVoiceChannelUids.delete(uid);
                                                discordUidSpeaking.delete(uid);
                                            }
                                        }
                                        scheduleQuickStatePush();
                                    }
                                }
                            });
                        }
                        if (isKookVoiceWs) {
                            for (const [existingSock] of Array.from(activeKookVoiceSockets.entries())) {
                                if (existingSock.readyState === NativeWebSocket.CLOSED) {
                                    activeKookVoiceSockets.delete(existingSock);
                                }
                            }
                            let rid = '';
                            let pid = '';
                            try {
                                const parsedWsUrl = new URL(urlStr);
                                rid = (parsedWsUrl.searchParams.get('roomId') || '').trim();
                                pid = (parsedWsUrl.searchParams.get('peerId') || '').trim();
                            } catch (_) {}

                            const hadOtherOpenSocket = activeKookVoiceSockets.size > 0;
                            kookSockState = {
                                roomId: rid,
                                uids: new Set(),
                                ssrcs: new Set(),
                                mids: new Set(),
                                consumerIds: new Set(),
                                cnames: new Set()
                            };
                            activeKookVoiceSockets.set(sock, kookSockState);
                            if (!hadOtherOpenSocket) {
                                const prevChId = kookCurrentChannelId;
                                const prevChName = kookCurrentChannelName;
                                activeKookVoiceWs = sock;
                                resetKookVoiceRoomState();
                                if (rid) {
                                    kookCurrentChannelId = rid;
                                    if (rid === prevChId && prevChName) {
                                        kookCurrentChannelName = prevChName;
                                    }
                                }
                            } else if (!kookCurrentChannelId && rid) {
                                kookCurrentChannelId = rid;
                            }
                            if (isKookUserId(pid)) {
                                kookSelfUid = pid;
                            }
                            sock.addEventListener('close', () => {
                                const closedState = activeKookVoiceSockets.get(sock) || kookSockState;
                                activeKookVoiceSockets.delete(sock);
                                for (const [otherSock] of Array.from(activeKookVoiceSockets.entries())) {
                                    if (otherSock.readyState === NativeWebSocket.CLOSED) {
                                        activeKookVoiceSockets.delete(otherSock);
                                    }
                                }
                                if (activeKookVoiceSockets.size === 0) {
                                    activeKookVoiceWs = null;
                                    resetKookVoiceRoomState();
                                    scheduleQuickStatePush();
                                } else {
                                    if (activeKookVoiceWs === sock) {
                                        const nextEntry = activeKookVoiceSockets.entries().next().value;
                                        activeKookVoiceWs = nextEntry ? nextEntry[0] : null;
                                        if (nextEntry && nextEntry[1] && nextEntry[1].roomId) {
                                            kookCurrentChannelId = nextEntry[1].roomId;
                                        }
                                    }
                                    cleanupKookSocketExclusiveState(closedState);
                                    scheduleQuickStatePush();
                                }
                            });
                        }

                        sock.addEventListener('message', (ev) => {
                            try {
                                const d = ev && ev.data;
                                if (typeof d === 'string') {
                                    if (isDiscordVoiceWs) {
                                        if (d.length < 65536 && d[0] === '{') {
                                            try {
                                                parseDiscordVoiceGatewayFrame(JSON.parse(d), discordSockState);
                                            } catch (_) {}
                                        }
                                        return;
                                    }
                                    if (isKookVoiceWs) {
                                        if (activeKookVoiceSockets.has(sock) && d.length < 131072 && d[0] === '{') {
                                            try {
                                                parseKookVoiceGatewayFrame(JSON.parse(d), sock, kookSockState);
                                            } catch (_) {}
                                        }
                                        return;
                                    }
                                    ingestJsonTextSafe(d);
                                } else if (d instanceof ArrayBuffer) {
                                    ingestArrayBufferJsonSafe(d);
                                } else if (typeof Blob !== 'undefined' && d instanceof Blob && d.size >= 2 && d.size <= 512 * 1024) {
                                    d.slice(0, 16).arrayBuffer().then((hdr) => {
                                        const bytes = new Uint8Array(hdr);
                                        let i = 0;
                                        while (i < bytes.length && (bytes[i] === 0x20 || bytes[i] === 0x09 || bytes[i] === 0x0A || bytes[i] === 0x0D)) {
                                            i++;
                                        }
                                        if (i < bytes.length && (bytes[i] === 0x7B || bytes[i] === 0x5B)) {
                                            return d.text().then(ingestJsonTextSafe);
                                        }
                                    }).catch(() => {});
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
                let dbDone = false;
                const finishDb = () => {
                    if (dbDone) return;
                    dbDone = true;
                    if (--pendingDbs <= 0) idbScanInProgress = false;
                };
                try {
                    const req = window.indexedDB.open(dbInfo.name);
                    req.onupgradeneeded = () => {
                        // Never create or upgrade a database on passive scan (L-09).
                        try {
                            if (req.transaction) req.transaction.abort();
                        } catch (_) {}
                    };
                    req.onsuccess = () => {
                        const db = req.result;
                        db.onversionchange = () => {
                            try { db.close(); } catch (_) {}
                        };
                        try {
                            const storeNames = Array.from(db.objectStoreNames || []).slice(0, 16);
                            if (storeNames.length === 0) {
                                db.close();
                                finishDb();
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
                                finishDb();
                            };
                        } catch (_) {
                            try { db.close(); } catch (_) {}
                            finishDb();
                        }
                    };
                    req.onerror = req.onblocked = () => {
                        finishDb();
                    };
                } catch (_) {
                    finishDb();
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

    if (PLATFORM === 'oopz' && typeof Storage !== 'undefined' && Storage.prototype && typeof Storage.prototype.setItem === 'function') {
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
                        window.setTimeout(() => ingestLocalStorageValue(value), 0);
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
    function resolveAbsoluteAssetUrl(raw) {
        if (!raw || typeof raw !== 'string') return '';
        const s = raw.trim();
        if (!s) return '';
        if (s.startsWith('data:image/') || /^https?:\/\//i.test(s)) return s;
        if (s.startsWith('//')) return 'https:' + s;
        try {
            return new URL(s, window.location.origin).href;
        } catch (_) {
            return s;
        }
    }

    function extractAvatarUrl(el) {
        if (!el) return '';
        const img = el.querySelector('img[src]');
        if (img && img.src) return resolveAbsoluteAssetUrl(img.src);
        const selfStyle = el.style && el.style.backgroundImage ? el.style.backgroundImage : '';
        if (selfStyle) {
            const sm = selfStyle.match(/url\(["']?([^"')]+)["']?\)/i);
            if (sm && sm[1]) return resolveAbsoluteAssetUrl(sm[1]);
        }
        const bgEl = el.querySelector('[style*="background-image"]');
        if (bgEl) {
            const m = (bgEl.style.backgroundImage || '').match(/url\(["']?([^"')]+)["']?\)/i);
            if (m && m[1]) return resolveAbsoluteAssetUrl(m[1]);
        }
        return '';
    }

    function scrapeDiscordVoiceState(activePc) {
        let selfName = '';
        const selfNameEl = document.querySelector(
            '[class*="panels"] [class*="panelTitleContainer"] [class*="title"], ' +
            '[class*="panels"] [class*="title"], ' +
            '[class*="panels"] [class*="nameTag"] [data-text-variant]'
        );
        if (selfNameEl) selfName = (selfNameEl.textContent || '').trim();

        const rtcBar = document.querySelector('[class*="rtcConnectionStatusConnected"], [class*="rtcConnectionStatus"]');
        const channelEl = document.querySelector(
            '[class*="rtcConnectionStatus"] a[href*="/channels/"], ' +
            '[class*="connection_"] a[href*="/channels/"], ' +
            '[class*="subtext"][class*="channel"]'
        );
        const channelName = channelEl ? (channelEl.textContent || '').trim() : '';
        const inVoiceChannel = !!rtcBar || activePc || capturedTracks.size > 0;
        if (!inVoiceChannel) {
            return { inVoiceChannel: false, channelName, selfName, participants: [] };
        }

        let voiceListRoot = document;
        const channelHref = channelEl && channelEl.getAttribute ? (channelEl.getAttribute('href') || '') : '';
        const chMatch = channelHref.match(/\/channels\/[^/]+\/(\d{15,22})/);
        if (chMatch && chMatch[1]) {
            const navItem = document.querySelector('[data-list-item-id="channels___' + chMatch[1] + '"]');
            if (navItem) {
                const container = (typeof navItem.closest === 'function' ? navItem.closest('li') : null) || navItem.parentElement;
                if (container && container.querySelector('[class*="voiceUser"]')) {
                    voiceListRoot = container;
                }
            }
        }

        const tileByUid = new Map();
        const tileByName = new Map();
        const tiles = document.querySelectorAll('[data-selenium-video-tile]');
        for (const tile of tiles) {
            const uid = (tile.getAttribute('data-selenium-video-tile') || '').trim();
            if (!isDiscordSnowflake(uid)) continue;
            const titleEl = tile.querySelector('[class*="overlayTitleText"], [class*="overlayTitle"], [class*="avatarWrapper"][aria-label]');
            const tName = (
                (titleEl && titleEl.getAttribute && titleEl.getAttribute('aria-label')) ||
                (titleEl && titleEl.textContent) ||
                ''
            ).trim();
            const tAvatar = extractAvatarUrl(tile);
            const borderEl = tile.querySelector('[class*="border_"]');
            const tSpeaking = !!(
                tile.querySelector('[class*="speaking"], [class*="avatarSpeaking"]') ||
                (borderEl && borderEl.className && /speaking/i.test(String(borderEl.className))) ||
                discordUidSpeaking.get(uid) === true
            );
            const info = { uid, name: tName, avatarUrl: tAvatar, isSpeaking: tSpeaking };
            tileByUid.set(uid, info);
            if (tName) {
                tileByName.set(tName.toLowerCase(), info);
                upsertNetworkUserEntry(uid, tName, tAvatar, false);
            }
        }

        const participants = [];
        const rows = voiceListRoot.querySelectorAll('[class*="voiceUser"]');
        const seen = new Set();

        for (const row of rows) {
            const nameEl = row.querySelector('[class*="usernameFont"], [class*="username_"]');
            const avatarEl = row.querySelector('[class*="userAvatar"], [class*="avatar_"]');
            if (!nameEl || !avatarEl) continue;

            const rawName = (nameEl.textContent || '').trim();
            if (!rawName) continue;

            const avatarUrl = extractAvatarUrl(avatarEl) || extractAvatarUrl(row);
            const isSelf = !!selfName && rawName.toLowerCase() === selfName.toLowerCase();

            let uid = extractDiscordSnowflakeFromToken(avatarUrl);
            if (!uid) {
                const tileHit = tileByName.get(rawName.toLowerCase());
                if (tileHit && tileHit.uid) uid = tileHit.uid;
            }
            if (!uid && isSelf && isDiscordSnowflake(discordSelfUid)) {
                uid = discordSelfUid;
            }

            const dedupeKey = uid ? ('uid:' + uid) : ('name:' + rawName);
            if (seen.has(dedupeKey)) continue;
            seen.add(dedupeKey);

            if (uid && !isSelf) {
                discordVoiceChannelUids.add(uid);
                upsertNetworkUserEntry(uid, rawName, avatarUrl, false);
            }

            const isSpeaking = !!(
                row.querySelector('[class*="avatarSpeaking"], [class*="speaking"]') ||
                (avatarEl.className && /speaking/i.test(String(avatarEl.className))) ||
                (row.className && /speaking/i.test(String(row.className))) ||
                (uid && discordUidSpeaking.get(uid) === true)
            );

            participants.push({
                id: uid ? ('discord:' + uid) : ('discord:' + rawName),
                uid: uid,
                name: rawName,
                avatarUrl: avatarUrl,
                isSelf: isSelf,
                isSpeaking: isSpeaking
            });
        }

        for (const [uid, info] of tileByUid.entries()) {
            const isSelf = (discordSelfUid && uid === discordSelfUid) ||
                (!!selfName && !!info.name && info.name.toLowerCase() === selfName.toLowerCase());
            if (isSelf || !info.name) continue;
            if (!participants.some((p) => (p.uid && p.uid === uid) || (!p.uid && p.name === info.name))) {
                participants.push({
                    id: 'discord:' + uid,
                    uid: uid,
                    name: info.name,
                    avatarUrl: info.avatarUrl,
                    isSelf: false,
                    isSpeaking: info.isSpeaking
                });
            }
        }

        const remoteList = participants.filter((p) => !p.isSelf);
        if (remoteList.length === 1 && !remoteList[0].uid && discordVoiceChannelUids.size === 1) {
            const onlyUid = Array.from(discordVoiceChannelUids)[0];
            if (isDiscordSnowflake(onlyUid)) {
                remoteList[0].uid = onlyUid;
                remoteList[0].id = 'discord:' + onlyUid;
                remoteList[0].isSpeaking = remoteList[0].isSpeaking || (discordUidSpeaking.get(onlyUid) === true);
                upsertNetworkUserEntry(onlyUid, remoteList[0].name, remoteList[0].avatarUrl, false);
            }
        }

        return { inVoiceChannel: true, channelName, selfName, participants };
    }

    function escapeCssAttrValue(val) {
        const s = String(val || '');
        if (typeof CSS !== 'undefined' && typeof CSS.escape === 'function') {
            return CSS.escape(s);
        }
        return s.replace(/["\\\r\n\f]/g, '\\$&');
    }

    function collectContiguousKookMemberRows(anchorRow) {
        if (!anchorRow) return [];
        let first = anchorRow;
        while (first.previousElementSibling && first.previousElementSibling.classList && first.previousElementSibling.classList.contains('ka11y-voice-member')) {
            first = first.previousElementSibling;
        }
        const rows = [];
        let cur = first;
        while (cur && cur.classList && cur.classList.contains('ka11y-voice-member')) {
            rows.push(cur);
            cur = cur.nextElementSibling;
        }
        return rows;
    }

    function scrapeKookVoiceState(activePc) {
        let selfName = kookSelfName || '';
        if (!selfName && kookSelfUid) {
            const selfEntry = lookupUserByIdOrAliases(kookSelfUid);
            if (selfEntry && selfEntry.name) selfName = selfEntry.name;
        }

        const voiceBar = document.querySelector(
            '.audio-box .connect-info-wrapper, ' +
            '.audio-box .audio-box-top, ' +
            '.audio-box a.connect-status, ' +
            '.audio-box .singal-component'
        );
        const inVoiceChannel = !!voiceBar || activePc || capturedTracks.size > 0;
        if (!inVoiceChannel) {
            return { inVoiceChannel: false, channelName: '', selfName, participants: [] };
        }

        const selfChannelRow = document.querySelector('.ka11y-voice-member[data-user-channelid]:not([data-user-channelid=""])');
        if (selfChannelRow) {
            const domChId = (selfChannelRow.getAttribute('data-user-channelid') || '').trim();
            if (domChId && !kookCurrentChannelId) {
                kookCurrentChannelId = domChId;
            }
            const domSelfUid = (selfChannelRow.getAttribute('data-user-id') || '').trim();
            if (isKookUserId(domSelfUid) && !kookSelfUid) {
                kookSelfUid = domSelfUid;
            }
            const domSelfNameEl = selfChannelRow.querySelector('.user-name, [class*="user-name"]');
            const domSelfName = (domSelfNameEl && domSelfNameEl.textContent || '').trim();
            if (domSelfName && !selfName) {
                selfName = domSelfName;
                if (!kookSelfName) kookSelfName = domSelfName;
            }
        }

        const channelEl = document.querySelector('.audio-box a.connect-status');
        let channelName = channelEl ? (channelEl.textContent || '').trim() : '';
        if (!channelName && kookCurrentChannelName) {
            channelName = kookCurrentChannelName;
        }
        if (!channelName && kookCurrentChannelId) {
            try {
                const chItem = document.querySelector('.audio-channel-item[data-channelid="' + escapeCssAttrValue(kookCurrentChannelId) + '"] .text');
                if (chItem) channelName = (chItem.textContent || '').trim();
            } catch (_) {}
        }

        const selfAvatarEl = document.querySelector('.app-self-info img.kook-avatar-picture-static, .app-self-info img[src]');
        const selfAvatarBase = selfAvatarEl && selfAvatarEl.src ? selfAvatarEl.src.split('?')[0] : '';

        let rows = [];
        if (kookCurrentChannelId) {
            try {
                const chHeader = document.querySelector('.audio-channel-item[data-channelid="' + escapeCssAttrValue(kookCurrentChannelId) + '"]');
                if (chHeader) {
                    let sib = chHeader.nextElementSibling;
                    while (sib && sib.classList && sib.classList.contains('ka11y-voice-member')) {
                        rows.push(sib);
                        sib = sib.nextElementSibling;
                    }
                }
            } catch (_) {}
        }
        if (rows.length === 0 && selfChannelRow) {
            rows = collectContiguousKookMemberRows(selfChannelRow);
        }
        if (rows.length === 0 && kookSelfUid) {
            try {
                const selfByUidRow = document.querySelector('.ka11y-voice-member[data-user-id="' + escapeCssAttrValue(kookSelfUid) + '"]');
                if (selfByUidRow) {
                    rows = collectContiguousKookMemberRows(selfByUidRow);
                }
            } catch (_) {}
        }

        const participants = [];
        const seenKeys = new Set();

        for (const row of rows) {
            const uid = (row.getAttribute('data-user-id') || '').trim();
            const nameEl = row.querySelector('.user-name, [class*="user-name"]');
            const rawName = ((nameEl && nameEl.textContent) || '').trim();
            if (!rawName && !uid) continue;

            const dedupeKey = uid || rawName;
            if (seenKeys.has(dedupeKey)) continue;
            seenKeys.add(dedupeKey);

            const avatarUrl = extractAvatarUrl(row);
            const avatarBase = avatarUrl ? avatarUrl.split('?')[0] : '';
            const isSelf = !!(
                (uid && kookSelfUid && uid === kookSelfUid) ||
                (selfName && rawName && rawName.toLowerCase() === selfName.toLowerCase()) ||
                (selfAvatarBase && avatarBase && selfAvatarBase === avatarBase)
            );

            if (isSelf && !selfName && rawName) {
                selfName = rawName;
                if (!kookSelfName) kookSelfName = rawName;
            }
            if (!isSelf && isKookUserId(uid)) {
                kookVoiceChannelUids.add(uid);
                upsertNetworkUserEntry(uid, rawName, avatarUrl, false);
            }

            const isSpeaking = !!(
                row.querySelector('.user-item-content.talk, .user-name.talk, [class*="in-speak"], [class*="speaking"]') ||
                (row.classList && row.classList.contains('talk')) ||
                (uid && kookUidSpeaking.get(uid) === true)
            );

            participants.push({
                id: uid ? ('kook:' + uid) : ('kook:' + rawName),
                uid: uid,
                name: rawName,
                avatarUrl: avatarUrl,
                isSelf: isSelf,
                isSpeaking: isSpeaking
            });
        }

        for (const uid of kookVoiceChannelUids) {
            if (kookSelfUid && uid === kookSelfUid) continue;
            if (participants.some((p) => p.uid === uid)) continue;
            const info = lookupUserByIdOrAliases(uid);
            if (!info || !info.name) continue;
            participants.push({
                id: 'kook:' + uid,
                uid: uid,
                name: info.name,
                avatarUrl: info.avatarUrl || '',
                isSelf: false,
                isSpeaking: kookUidSpeaking.get(uid) === true
            });
        }

        return { inVoiceChannel: true, channelName, selfName, participants };
    }

    function scrapeOopzVoiceState(activePc) {
        const voicePanel = document.querySelector('[class*="voice"], [class*="room-audio"], [class*="channel-connected"]');
        if (!activePc && capturedTracks.size === 0 && activeSdkSessionCount === 0 && !voicePanel) {
            return { inVoiceChannel: false, channelName: '', selfName: '', participants: [] };
        }

        let selfName = '';
        const selfEl = document.querySelector('[class*="self"] [class*="name"], [class*="my-info"] [class*="name"], [class*="user-card"] [class*="name"]');
        if (selfEl) selfName = (selfEl.textContent || '').trim();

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

    function lookupNetworkUserForTrack(t, cache) {
        if (cache && cache.has(t.trackId)) {
            return cache.get(t.trackId);
        }

        let resolved = null;
        const sdkUid = rtcTrackToUid.get(t.trackId) || '';
        if (sdkUid) {
            resolved = lookupUserByIdOrAliases(sdkUid);
        }

        if (!resolved) {
            const hintMsid = sdpTrackHints.get(t.trackId) || '';
            const hintCname = sdpTrackHints.get(t.trackId + ':cname') || '';
            const tokens = [sdkUid, t.streamId, t.trackId, hintMsid, hintCname];
            for (const tok of tokens) {
                if (!tok) continue;
                const hit = lookupUserByIdOrAliases(tok);
                if (hit) {
                    resolved = hit;
                    break;
                }
                // Match 24-40 char hex UIDs (e.g. Oopz ObjectIds starting with digits) BEFORE 4-20 digit numeric IDs.
                const matches = String(tok).match(/[0-9a-f]{24,40}|\d{4,20}/gi);
                if (matches) {
                    for (const subId of matches) {
                        const subHit = lookupUserByIdOrAliases(subId);
                        if (subHit) {
                            resolved = subHit;
                            break;
                        }
                    }
                    if (resolved) break;
                }
            }
        }

        if (cache) {
            cache.set(t.trackId, resolved);
        }
        return resolved;
    }

    const trackParticipantMap = new Map(); // trackId -> participant.id
    const confirmedTrackParticipants = new Set(); // trackIds matched via exact SDK/signaling UID
    let lastCorrelatedSnapshot = null;

    function buildCorrelatedState() {
        syncSdkTrackUidMappings();
        const activePc = hasActiveVoicePeerConnection();
        let scraped;
        if (PLATFORM === 'discord') scraped = scrapeDiscordVoiceState(activePc);
        else if (PLATFORM === 'kook') scraped = scrapeKookVoiceState(activePc);
        else scraped = scrapeOopzVoiceState(activePc);

        for (const [tid, rec] of Array.from(capturedTracks.entries())) {
            if (!rec.track || rec.track.readyState === 'ended' || isLocalSenderTrack(tid)) {
                cleanupTrack(tid, true);
            }
        }

        const allTrackRecords = Array.from(capturedTracks.values());
        const remoteParticipants = scraped.participants.filter((p) => !p.isSelf);
        const participantById = new Map(remoteParticipants.map((p) => [p.id, p]));
        const now = Date.now();

        // Zero stale RMS if no audio frames arrived for > 150 ms (DTX / muted / paused) (M-14).
        for (const t of allTrackRecords) {
            if (t.rms > 0 && (!t.lastFrameAt || (now - t.lastFrameAt) > 150)) {
                t.rms = 0;
            }
        }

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
            syncWorkletPauseState(t);
        }

        // 1. Exact signaling/SDK UID <-> DOM participant matching first (evicting stale/speculative owners)
        for (const t of visibleTrackRecords) {
            const exactUid = rtcTrackToUid.get(t.trackId) || '';
            if (!exactUid) continue;
            const exactP = remoteParticipants.find((p) =>
                (p.uid && p.uid === exactUid) ||
                p.id === (PLATFORM + ':' + exactUid)
            );
            if (exactP) {
                for (const [otherTrackId, mappedPid] of Array.from(trackParticipantMap.entries())) {
                    if (otherTrackId !== t.trackId &&
                        mappedPid === exactP.id &&
                        (rtcTrackToUid.get(otherTrackId) || '') !== exactUid) {
                        trackParticipantMap.delete(otherTrackId);
                        confirmedTrackParticipants.delete(otherTrackId);
                    }
                }
                trackParticipantMap.set(t.trackId, exactP.id);
                confirmedTrackParticipants.add(t.trackId);
            }
        }

        // Prune dead or unconfirmed stale participant mappings so renamed/rejoined users can rebind cleanly (M-14).
        for (const [tid, mappedPid] of Array.from(trackParticipantMap.entries())) {
            if (!capturedTracks.has(tid) || (!confirmedTrackParticipants.has(tid) && !participantById.has(mappedPid))) {
                trackParticipantMap.delete(tid);
                confirmedTrackParticipants.delete(tid);
            }
        }

        // 2. 1:1 speaking activity fallback only for still-unmapped tracks & participants
        // Build assignedParticipantIds only from currently visible tracks whose mapped participant exists (M-14).
        const assignedParticipantIds = new Set();
        for (const t of visibleTrackRecords) {
            const mappedPid = trackParticipantMap.get(t.trackId);
            if (mappedPid && participantById.has(mappedPid)) {
                assignedParticipantIds.add(mappedPid);
            }
        }
        const unmappedActiveTracks = visibleTrackRecords.filter((t) =>
            !trackParticipantMap.has(t.trackId) && ((now - t.lastActiveAt) < 1200 || t.rms > 0.008)
        );
        const unmappedSpeakingDom = remoteParticipants.filter((p) =>
            !assignedParticipantIds.has(p.id) && p.isSpeaking
        );
        if (unmappedActiveTracks.length === 1 && unmappedSpeakingDom.length === 1) {
            const uTrack = unmappedActiveTracks[0];
            const uPart = unmappedSpeakingDom[0];
            trackParticipantMap.set(uTrack.trackId, uPart.id);
            assignedParticipantIds.add(uPart.id);
            const exactUid = rtcTrackToUid.get(uTrack.trackId) || '';
            if (exactUid) {
                upsertNetworkUserEntry(exactUid, uPart.name, uPart.avatarUrl, false);
            }
        }

        const trackLookupCache = new Map();

        // 3. DOM order fallback only when neither exact participant nor network directory can resolve the track
        for (const t of visibleTrackRecords) {
            if (trackParticipantMap.has(t.trackId)) continue;
            const netHit = lookupNetworkUserForTrack(t, trackLookupCache);
            if (netHit && netHit.name) continue;
            const candidate = remoteParticipants.find((p) => !assignedParticipantIds.has(p.id));
            if (candidate) {
                trackParticipantMap.set(t.trackId, candidate.id);
                assignedParticipantIds.add(candidate.id);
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
        if (channelRemoteUids.length > 0) {
            for (const t of visibleTrackRecords) {
                const nu = lookupNetworkUserForTrack(t, trackLookupCache);
                if (nu && nu.id) {
                    assignedChannelUids.add(nu.id);
                }
            }
        }

        const tracks = visibleTrackRecords.map((t, idx) => {
            const pId = trackParticipantMap.get(t.trackId);
            const p = pId ? participantById.get(pId) : null;
            let netUser = (!p || !p.name) ? lookupNetworkUserForTrack(t, trackLookupCache) : null;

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

            if ((!p || !p.name) && (!netUser || !netUser.name)) {
                hasUnresolvedTrack = true;
            }
            const exactUid = rtcTrackToUid.get(t.trackId) || '';
            const resolvedName = (p && p.name) || (netUser && netUser.name) || ('发言人 ' + (idx + 1));
            const resolvedId = (PLATFORM === 'discord' && isDiscordSnowflake(exactUid))
                ? ('discord:' + exactUid)
                : ((PLATFORM === 'kook' && isKookUserId(exactUid))
                    ? ('kook:' + exactUid)
                    : (p ? p.id : (netUser ? ('net:' + netUser.id) : ('track:' + t.trackId))));
            const rawAvatar = (p && p.avatarUrl) || (netUser && netUser.avatarUrl) || '';
            const resolvedAvatar = requestAvatarDataUrl(rawAvatar);
            const gwSpeaking = exactUid
                ? (PLATFORM === 'kook' ? (kookUidSpeaking.get(exactUid) === true) : (discordUidSpeaking.get(exactUid) === true))
                : false;
            return {
                trackSlot: t.slot,
                trackId: t.trackId,
                sampleRate: t.sampleRate,
                speakerId: resolvedId,
                displayName: resolvedName,
                avatarUrl: resolvedAvatar,
                isSpeaking: t.rms > 0.008 || (p ? p.isSpeaking : false) || gwSpeaking
            };
        });

        if (hasUnresolvedTrack && PLATFORM === 'oopz') {
            scanLocalStorageForUsers();
            scanOopzIndexedDbForUsers();
        }

        const resultState = {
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
        lastCorrelatedSnapshot = resultState;
        return resultState;
    }

    const avatarDataUrlCache = new Map();
    const avatarFetchInFlight = new Set();
    const avatarFailedUrls = new Set();

    function cacheAvatarDataUrl(rawUrl, dataUrl) {
        avatarDataUrlCache.set(rawUrl, dataUrl);
        while (avatarDataUrlCache.size > 200) {
            const firstKey = avatarDataUrlCache.keys().next().value;
            if (firstKey === undefined) break;
            avatarDataUrlCache.delete(firstKey);
        }
    }

    function markAvatarFailed(rawUrl) {
        if (avatarFailedUrls.size >= 200) {
            avatarFailedUrls.clear();
        }
        avatarFailedUrls.add(rawUrl);
    }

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
                        cacheAvatarDataUrl(rawUrl, dataUrl);
                        pushDomState(true);
                    } else {
                        markAvatarFailed(rawUrl);
                    }
                } catch (_) {
                    markAvatarFailed(rawUrl);
                } finally {
                    avatarFetchInFlight.delete(rawUrl);
                }
            };
            img.onerror = () => {
                markAvatarFailed(rawUrl);
                avatarFetchInFlight.delete(rawUrl);
            };
            img.src = rawUrl;
        } catch (_) {
            markAvatarFailed(rawUrl);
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
            nativeFetch(rawUrl, { credentials: 'same-origin' })
                .then((resp) => {
                    if (!resp || !resp.ok) throw new Error('http ' + (resp ? resp.status : 0));
                    return resp.blob();
                })
                .then((blob) => createImageBitmap(blob))
                .then((bitmap) => {
                    try {
                        const dataUrl = drawBitmapToPngDataUrl(bitmap);
                        if (dataUrl && dataUrl.startsWith('data:image/png')) {
                            cacheAvatarDataUrl(rawUrl, dataUrl);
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

    function avatarKeyForDiff(url) {
        if (!url) return '';
        if (!url.startsWith('data:')) return url;
        const len = url.length;
        const mid = len >> 1;
        return 'd:' + len + ':' + url.slice(20, 36) + ':' + url.slice(Math.max(0, mid - 8), mid + 8) + ':' + url.slice(Math.max(0, len - 32), Math.max(0, len - 16));
    }

    function pushDomState(force) {
        if (!wsOpen || !ws || ws.readyState !== NativeWebSocket.OPEN) return;
        const state = buildCorrelatedState();
        const compactKey = JSON.stringify({
            p: state.platform,
            v: state.inVoiceChannel,
            c: state.channelName,
            t: state.tracks.map((x) => [x.trackSlot, x.trackId, x.speakerId, x.displayName, avatarKeyForDiff(x.avatarUrl), x.isSpeaking]),
            u: state.participants.map((x) => [x.id, x.name, avatarKeyForDiff(x.avatarUrl), x.isSpeaking])
        });
        const changed = compactKey !== lastStateJson;
        const now = Date.now();
        if (force || changed || (now - lastHeartbeatAt) >= 2500) {
            if (changed) {
                const activeCh = normalizeOopzChannelId(activeAgoraChannelId || oopzEnteredChannelId);
                const chSet = activeCh ? oopzChannelMembers.get(activeCh) : null;
                console.info(
                    '[VoicierVoice v1.9.0] sdkSessions=' + activeSdkSessionCount +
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
                // Read-only debug snapshot without side effects (no DOM re-mutation / IDB scan / avatar fetch) (L-09).
                const activeCh = normalizeOopzChannelId(activeAgoraChannelId || oopzEnteredChannelId);
                const chSet = activeCh ? oopzChannelMembers.get(activeCh) : null;
                const snap = lastCorrelatedSnapshot;
                return {
                    version: '1.9.0',
                    platform: PLATFORM,
                    wsOpen: wsOpen,
                    audioCtxState: sharedAudioCtx ? sharedAudioCtx.state : 'none',
                    bridgeAudioActive: isBridgeAudioActive(),
                    sdkSessions: activeSdkSessionCount,
                    sdkTracks: activeSdkRemoteTrackIds.size,
                    rtcTrackToUid: Array.from(rtcTrackToUid.entries()),
                    activeChannelId: PLATFORM === 'kook' ? kookCurrentChannelId : activeCh,
                    selfUid: PLATFORM === 'discord' ? discordSelfUid : (PLATFORM === 'kook' ? kookSelfUid : oopzSelfUid),
                    discordSelfUid: discordSelfUid,
                    discordVoiceGatewayHits: discordVoiceGatewayHits,
                    discordSsrcToUid: Array.from(discordSsrcToUid.entries()),
                    discordVoiceChannelUids: Array.from(discordVoiceChannelUids),
                    kookSelfUid: kookSelfUid,
                    kookCurrentChannelId: kookCurrentChannelId,
                    kookVoiceGatewayHits: kookVoiceGatewayHits,
                    kookSsrcToUid: Array.from(kookSsrcToUid.entries()),
                    kookMidToUid: Array.from(kookMidToUid.entries()),
                    kookConsumerIdToUid: Array.from(kookConsumerIdToUid.entries()),
                    kookVoiceChannelUids: Array.from(kookVoiceChannelUids),
                    managedAudioStates: Array.from(trackedAudioElements).map((el) => ({
                        tag: el.tagName,
                        muted: getNativeMuted(el),
                        isConnected: el.isConnected,
                        hasSrcObject: !!el.srcObject
                    })),
                    managedGainValues: Array.from(managedWebAudioGains).map((entry) => ({
                        gain: entry && entry.gainNode ? entry.gainNode.gain.value : null,
                        streamId: entry && entry.stream ? entry.stream.id : ''
                    })),
                    channelMembersCount: chSet ? chSet.size : 0,
                    fetchApiHits: fetchApiHits,
                    fetchJsonHits: fetchJsonHits,
                    irisEventHits: irisEventHits,
                    avatarCacheSize: avatarDataUrlCache.size,
                    dirSize: networkUserDirectory.size,
                    aliasSize: userIdAliases.size,
                    state: snap ? {
                        inVoiceChannel: snap.inVoiceChannel,
                        channelName: snap.channelName,
                        selfName: snap.selfName,
                        participants: snap.participants
                    } : null,
                    tracks: snap ? snap.tracks : Array.from(capturedTracks.values()).map((t) => ({
                        trackSlot: t.slot,
                        trackId: t.trackId,
                        sampleRate: t.sampleRate,
                        suppressed: t.suppressed,
                        rms: t.rms
                    }))
                };
            }
        });
    } catch (_) {}

    function collectLivePeerConnectionTrackIds() {
        const liveIds = new Set();
        for (const pc of Array.from(peerConnections)) {
            const cs = pc.connectionState;
            const ics = pc.iceConnectionState;
            if (cs === 'closed' || cs === 'failed' || ics === 'closed' || ics === 'failed') {
                removePeerConnection(pc);
                continue;
            }
            try {
                if (typeof pc.getReceivers === 'function') {
                    for (const r of pc.getReceivers()) {
                        if (r && r.track && r.track.readyState === 'live') {
                            liveIds.add(r.track.id);
                        }
                    }
                }
            } catch (_) {}
        }
        return liveIds;
    }

    connectWebSocket();
    window.setInterval(() => {
        for (const pc of Array.from(peerConnections)) {
            const cs = pc.connectionState;
            const ics = pc.iceConnectionState;
            if (cs === 'closed' || cs === 'failed' || ics === 'closed' || ics === 'failed') {
                removePeerConnection(pc);
                continue;
            }
            scanPeerConnectionReceivers(pc);
        }
        const livePcTrackIds = collectLivePeerConnectionTrackIds();
        const now = Date.now();
        for (const [tid, rec] of Array.from(capturedTracks.entries())) {
            const trackEnded = !rec.track || rec.track.readyState === 'ended';
            const ctxClosed = !!(rec.sourceNode && rec.sourceNode.context && rec.sourceNode.context.state === 'closed');
            const lastActivity = Math.max(rec.lastActiveAt || 0, rec.createdAt || 0);
            if (trackEnded || ctxClosed ||
                (rec.suppressed && !activeSdkRemoteTrackIds.has(tid) && !livePcTrackIds.has(tid) &&
                 rec.rms < 0.001 && (now - lastActivity) > 4000)) {
                cleanupTrack(tid, true);
            }
        }
        // Prune stale rtcTrackToUid entries whose tracks are no longer captured or live on any PC.
        if (rtcTrackToUid.size > 256) {
            for (const tid of Array.from(rtcTrackToUid.keys())) {
                if (!capturedTracks.has(tid) && !livePcTrackIds.has(tid)) {
                    rtcTrackToUid.delete(tid);
                }
            }
        }
        syncAllMediaElementsMuteState();
        pushDomState(false);
    }, 800);
})();
