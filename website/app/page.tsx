import Footer from "@/components/Footer";
import HeadlineResults from "@/components/HeadlineResults";
import Hero from "@/components/Hero";
import Nav from "@/components/Nav";

export default function Home() {
  return (
    <>
      <Nav />
      <main>
        <Hero />
        <HeadlineResults />
      </main>
      <Footer />
    </>
  );
}
