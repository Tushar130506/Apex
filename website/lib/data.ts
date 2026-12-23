import headlineJson from "../data/headline.json";
import calibrationJson from "../data/calibration.json";
import raceForecastJson from "../data/race_forecast.json";
import seasonJson from "../data/season.json";
import strategyJson from "../data/strategy.json";
import fitJson from "../data/fit.json";
import tracksJson from "../data/tracks.json";
import trackModelsJson from "../data/track_models.json";
import resultsJson from "../data/results.json";

/** A 95% interval on a difference; `established` is true only when it excludes zero. */
export type Interval = {
  mean: number;
  low: number;
  high: number;
  established: boolean;
};

/** A mean with its 95% interval (no verdict). */
export type MeanInterval = { mean: number; low: number; high: number };

export type Headline = {
  races: number;
  first_season: number;
  last_season: number;
  log_loss: { model: number; grid_only: number; difference: Interval };
  winner_accuracy: { model: number; pole_sitter: number; difference: Interval };
  winner_in_top_three: number;
  championship: {
    checkpoints: number;
    seasons: number[];
    champion_was_favourite: number;
  };
};

export type CalibrationBin = {
  band: string;
  rows: number;
  predicted: number;
  observed: number;
};

export type Calibration = { win: CalibrationBin[]; podium: CalibrationBin[] };

export type RaceForecastDriver = {
  position: number;
  driver: string;
  team: string;
  grid: number | null;
  win: number;
  podium: number;
  points: number;
  expected_position: number;
};

export type RaceForecast = {
  race_id: string;
  track: string;
  mode: string;
  trained_on_races: number;
  drivers: RaceForecastDriver[];
};

export type SeasonDriver = {
  driver: string;
  team: string;
  current_points: number;
  expected_points: number;
  points_p05: number;
  points_p95: number;
  win_probability: number;
  title_status: "clinched" | "eliminated" | string;
};

export type Season = {
  season: number;
  completed_races: number;
  remaining: { race_id: string; track: string }[];
  drivers: SeasonDriver[];
};

export type Strategy = {
  races: number;
  drivers: number;
  calibration_seasons: number[];
  stop_count: {
    simulator_tuned: MeanInterval;
    simulator_untuned: MeanInterval;
    last_year_same_circuit: MeanInterval;
    always_one_stop: MeanInterval;
  };
  first_stop_error_laps: {
    simulator_tuned: MeanInterval;
    simulator_untuned: MeanInterval;
    last_year_same_circuit: MeanInterval;
  };
  compound: {
    simulator_tuned: MeanInterval;
    simulator_untuned: MeanInterval;
    always_hard: MeanInterval;
    last_year_same_circuit: MeanInterval;
  };
  stop_count_vs_one_stop: Interval;
  first_stop_closer_than_last_year: Interval;
};

export type FitVariant = {
  variant: string;
  in_sample: number;
  out_of_sample: number;
  minus_published: Interval;
};

export type Fit = { variants: FitVariant[] };

export const headline: Headline = headlineJson;
export const calibration: Calibration = calibrationJson;
export const raceForecast: RaceForecast = raceForecastJson;
export const season: Season = seasonJson;
export const strategy: Strategy = strategyJson;
export const fit: Fit = fitJson;

/** One circuit in the lap view: its outline and APEX's measured tyre wear there. */
export type Track = {
  name: string;
  gp: string;
  /** Races at this circuit in the race-pace study. */
  races: number;
  length_km: number;
  corners: number;
  /** Seconds a lap lost per lap on the same tyres, and its quadratic term. */
  deg: number;
  quad: number;
  /** Seconds a lap lost after 20 laps (shrunk towards the all-circuit median). */
  deg20: number;
  /** Range of the lap-20 loss across races, as text, e.g. "-1.24 to 1.54". */
  deg20_range: string;
  /** Centreline, metres east and south of the centre, evenly spaced. */
  outline: [number, number][];
  /** Each team's measured race pace in the latest race here, fastest first. */
  field: Field;
};

export type FieldTeam = {
  team: string;
  /** Race pace against the field's median team, % of a lap (negative = faster). */
  gap_pct: number;
  /** Tyre wear against the median team, seconds a lap per lap. */
  deg_rel: number;
};

export type Field = { race_id: string; season: number; teams: FieldTeam[] };

export type TrackId = "losail" | "bahrain" | "suzuka" | "monza" | "silverstone";

export const tracks = tracksJson as Record<TrackId, Track>;
export const TRACK_IDS = Object.keys(tracksJson) as TrackId[];

/** One 2026 circuit as a 3D model, built from one OpenF1 race lap. */
export type TrackModel = {
  id: string;
  race_id: string;
  /** Circuit name as OpenF1 gives it, e.g. "Spa-Francorchamps". */
  name: string;
  race_name: string;
  /** The lap the shape comes from. */
  lap: { driver: string; lap: number };
  /** Evenly spaced centreline, metres: x east, y north (both mean 0), z height above the lowest point. */
  points: [number, number, number][];
  length_m: number;
  /** Highest minus lowest point, metres (not exaggerated). */
  elevation_m: number;
  /** Indices into `points` where sectors 1, 2 and 3 start. */
  sectors: number[];
  /** Corners detected from the slowest points of the lap (speed minima); not official numbering. */
  corners: { n: number; index: number }[];
  forecast: {
    picks: { driver: string; team: string; win: number }[];
    podium: string[];
  };
};

export type TrackModels = {
  source: string;
  /** Heights are drawn this many times taller than the plan scale. */
  height_exaggeration: number;
  tracks: TrackModel[];
  skipped: { race_id: string; reason: string }[];
};

export const trackModels = trackModelsJson as TrackModels;

/** One walk-forward race: APEX's most likely winner against the actual winner. */
export type RaceResult = {
  race_id: string;
  season: number;
  round: number;
  name: string;
  pick: string;
  pick_team: string;
  pick_probability: number;
  winner: string;
  winner_team: string;
  /** Win probability APEX gave the driver who won. */
  winner_probability: number;
  /** Where the winner sat in APEX's order of win probability (1 = the pick won). */
  winner_rank: number;
  winner_grid: number | null;
  pole_won: boolean;
  correct: boolean;
};

export type SeasonResult = {
  season: number;
  races: number;
  /** Races where APEX's top pick won. */
  picked: number;
  /** Races where the winner was among APEX's three most likely winners. */
  top_three: number;
  /** Races won from pole. */
  pole_won: number;
};

export type Results = { seasons: SeasonResult[]; races: RaceResult[] };

export const results: Results = resultsJson;

/**
 * Where a race was really held, when its name says otherwise. Round 16 of 2026
 * kept the Bahrain name but ran at Sepang: OpenF1's meeting name is
 * "FORMULA 1 GULF AIR BAHRAIN GRAND PRIX IN MALAYSIA 2026".
 */
export const HELD_AT: Record<string, string> = { "2026_16": "Held at Sepang, Malaysia" };
