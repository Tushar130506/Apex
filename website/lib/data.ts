import headlineJson from "../data/headline.json";
import calibrationJson from "../data/calibration.json";
import raceForecastJson from "../data/race_forecast.json";
import seasonJson from "../data/season.json";
import strategyJson from "../data/strategy.json";
import fitJson from "../data/fit.json";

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
