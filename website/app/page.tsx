import CalibrationSection from "@/components/CalibrationSection";
import ChampionshipSection from "@/components/ChampionshipSection";
import Footer from "@/components/Footer";
import HeadlineResults from "@/components/HeadlineResults";
import Hero from "@/components/Hero";
import Nav from "@/components/Nav";
import RaceForecastSection from "@/components/RaceForecastSection";

export default function Home() {
  return (
    <>
      <Nav />
      <main>
        <Hero />
        <HeadlineResults />
        <CalibrationSection />
        <RaceForecastSection />
        <ChampionshipSection />
      </main>
      <Footer />
    </>
  );
}
