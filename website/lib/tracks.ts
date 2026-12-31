import tracksJson from "../data/tracks.json";
import type { Track, TrackId } from "./data";

export const tracks = tracksJson as unknown as Record<TrackId, Track>;
export const TRACK_IDS = Object.keys(tracksJson) as TrackId[];
