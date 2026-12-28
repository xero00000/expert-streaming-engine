import { Navbar } from './components/Navbar';
import { HeroSection } from './components/HeroSection';
import { RigPlanner } from './components/RigPlanner';
import { BenchmarksSection } from './components/BenchmarksSection';
import { ModelsSection } from './components/ModelsSection';
import { StudioSection } from './components/StudioSection';
import { ArchitectureFooter } from './components/ArchitectureFooter';
import { useGitHubReleases } from './hooks/useGitHubReleases';
import { useBenchmarks } from './hooks/useBenchmarks';
import { useHFModels } from './hooks/useHFModels';

export function App() {
  const { release, detectedOS } = useGitHubReleases();
  const { benchmarks, liveCommunityCount, loading } = useBenchmarks();
  const { models, totalDownloads, isLive } = useHFModels();

  return (
    <div className="app-shell">
      <Navbar release={release} />
      <main>
        <HeroSection release={release} detectedOS={detectedOS} />
        <RigPlanner />
        <BenchmarksSection
          benchmarks={benchmarks}
          liveCommunityCount={liveCommunityCount}
          loading={loading}
        />
        <ModelsSection
          models={models}
          totalDownloads={totalDownloads}
          isLive={isLive}
        />
        <StudioSection />
        <ArchitectureFooter />
      </main>
    </div>
  );
}
