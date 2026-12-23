import CalibrationSection from "@/components/CalibrationSection";
import ChampionshipSection from "@/components/ChampionshipSection";
import Footer from "@/components/Footer";
import HeadlineResults from "@/components/HeadlineResults";
import Hero from "@/components/Hero";
import Nav from "@/components/Nav";
import StrategySection from "@/components/StrategySection";
import ChecksSection from "@/components/ChecksSection";
import HowItWorks from "@/components/HowItWorks";
import Limitations from "@/components/Limitations";
import RaceForecastSection from "@/components/RaceForecastSection";
import LapSection from "@/components/LapSection";
import TrackExplorer from "@/components/TrackExplorer";
import RaceResultsSection from "@/components/RaceResultsSection";

export default function Home() {
  return (
    <>
      <Nav />
      <main id="main">
        <Hero />
        <HeadlineResults />
        <RaceResultsSection />
        <CalibrationSection />
        <RaceForecastSection />
        <ChampionshipSection />
        <LapSection />
        <TrackExplorer />
        <StrategySection />
        <ChecksSection />
        <HowItWorks />
        <Limitations />
      </main>
      <Footer />
    </>
  );
}
