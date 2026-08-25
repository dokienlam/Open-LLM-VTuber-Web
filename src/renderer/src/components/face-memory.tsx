import { useEffect, useRef } from "react";
import * as faceapi from "face-api.js";
import { useWebSocket } from "@/context/websocket-context";

// Runs a separate, always-on low-res camera feed dedicated to face
// recognition (distinct from the user-toggled camera used for vision/LLM
// image input). Only sends a 128-float descriptor + estimated gender over
// the websocket every DETECT_INTERVAL_MS — never raw images.
const MODEL_URL = "./models";
const DETECT_INTERVAL_MS = 4000;

let modelsLoadedPromise: Promise<void> | null = null;
function loadModels(): Promise<void> {
  if (!modelsLoadedPromise) {
    modelsLoadedPromise = Promise.all([
      faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
      faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
      faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL),
      faceapi.nets.ageGenderNet.loadFromUri(MODEL_URL),
    ]).then(() => undefined);
  }
  return modelsLoadedPromise;
}

export default function FaceMemory(): null {
  const { sendMessage } = useWebSocket();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    let cancelled = false;
    let intervalId: number | undefined;

    async function start(): Promise<void> {
      try {
        await loadModels();
        if (cancelled) return;
        if (!navigator.mediaDevices?.getUserMedia) return;

        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 320 }, height: { ideal: 240 } },
        });
        if (cancelled) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;

        const video = document.createElement("video");
        video.srcObject = stream;
        video.muted = true;
        video.playsInline = true;
        await video.play();
        videoRef.current = video;

        intervalId = window.setInterval(async () => {
          if (!videoRef.current) return;
          try {
            const result = await faceapi
              .detectSingleFace(videoRef.current, new faceapi.TinyFaceDetectorOptions())
              .withFaceLandmarks()
              .withFaceDescriptor()
              .withAgeAndGender();
            if (result?.descriptor) {
              sendMessage({
                type: "face-descriptor",
                faceEmbedding: Array.from(result.descriptor),
                gender: result.gender,
                genderProbability: result.genderProbability,
              });
            }
          } catch (err) {
            console.error("[face-memory] detection failed:", err);
          }
        }, DETECT_INTERVAL_MS);
      } catch (err) {
        console.error("[face-memory] camera/model init failed:", err);
      }
    }

    start();

    return () => {
      cancelled = true;
      if (intervalId) window.clearInterval(intervalId);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
    };
  }, [sendMessage]);

  return null;
}
