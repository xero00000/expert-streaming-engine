import { useState } from 'react';
import { Menu, X, ExternalLink } from 'lucide-react';
import { ReleaseSnapshot } from '../types';

interface NavbarProps {
  release: ReleaseSnapshot;
}

const NAV_LINKS = [
  { label: 'Benchmarks', href: '#benchmarks', external: false },
  { label: 'Rig Planner', href: '#planner', external: false },
  { label: 'Models', href: '#models', external: false },
  { label: 'Studio', href: '#studio', external: false },
  {
    label: 'Docs',
    href: 'https://github.com/xero00000/expert-streaming-engine/blob/main/docs/START_HERE.md',
    external: true,
  },
  {
    label: 'GitHub',
    href: 'https://github.com/xero00000/expert-streaming-engine',
    external: true,
  },
  {
    label: 'Discord',
    href: 'https://discord.gg/A7cHGupjKx',
    external: true,
  },
];

export function Navbar({ release }: NavbarProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <div className="navbar-brand-group">
          <a href="#top" className="brand-link" aria-label="Expert Streaming Engine Home">
            <span className="brand-mark" aria-hidden="true">
              <svg width="24" height="24" viewBox="0 0 64 64" fill="none">
                <rect width="64" height="64" rx="12" fill="#34d399" />
                <path
                  d="M19 16H45V23H27.5V28.5H42V35H27.5V41H45.5V48H19V16Z"
                  fill="#090d0c"
                />
              </svg>
            </span>
            <span className="brand-wordmark">ESE</span>
            <span className="brand-sub">Expert Streaming Engine</span>
          </a>

          <a
            href={release.releaseUrl}
            target="_blank"
            rel="noreferrer"
            className="version-pill"
            title={`Latest release ${release.tag} (${release.publishedAt})`}
          >
            <span className="live-dot" aria-hidden="true" />
            <span className="mono">{release.tag}</span>
          </a>
        </div>

        <nav className="navbar-links" aria-label="Primary navigation">
          {NAV_LINKS.map((link) => (
            <a
              key={link.label}
              href={link.href}
              target={link.external ? '_blank' : undefined}
              rel={link.external ? 'noreferrer' : undefined}
              className="nav-link"
            >
              <span>{link.label}</span>
              {link.external && <ExternalLink size={12} className="nav-ext-icon" />}
            </a>
          ))}
        </nav>

        <button
          type="button"
          className="mobile-menu-btn"
          aria-label={mobileOpen ? 'Close menu' : 'Open menu'}
          aria-expanded={mobileOpen}
          onClick={() => setMobileOpen((v) => !v)}
        >
          {mobileOpen ? <X size={18} /> : <Menu size={18} />}
        </button>
      </div>

      {mobileOpen && (
        <nav className="mobile-nav-drawer" aria-label="Mobile navigation">
          <div className="container mobile-nav-list">
            {NAV_LINKS.map((link) => (
              <a
                key={link.label}
                href={link.href}
                target={link.external ? '_blank' : undefined}
                rel={link.external ? 'noreferrer' : undefined}
                className="mobile-nav-link"
                onClick={() => setMobileOpen(false)}
              >
                <span>{link.label}</span>
                {link.external && <ExternalLink size={14} />}
              </a>
            ))}
          </div>
        </nav>
      )}
    </header>
  );
}
