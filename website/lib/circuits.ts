import trackModelsJson from "../data/track_models.json";
import type { TrackModels } from "./data";

export const trackModels = trackModelsJson as unknown as TrackModels;

/** The circuit at the top of the page: Spa, the most elevation on the calendar. */
export const HERO_CIRCUIT = {
  track: trackModels.tracks.find((t) => t.id === "spa") ?? trackModels.tracks[0],
  exaggeration: trackModels.height_exaggeration,
};
