export default function PremiumBackdrop() {
  return (
    <div className="premium-backdrop" aria-hidden="true">
      <div className="premium-noise" />
      <div className="premium-glow glow-a" />
      <div className="premium-glow glow-b" />
      <div className="premium-grid-floor" />

      <div className="cricket-orbit-scene">
        <div className="orbit orbit-one" />
        <div className="orbit orbit-two" />
        <div className="orbit orbit-three" />
        <div className="cricket-ball-3d">
          <span className="ball-seam seam-a" />
          <span className="ball-seam seam-b" />
          <span className="ball-highlight" />
        </div>
        <div className="data-satellite satellite-a">AI</div>
        <div className="data-satellite satellite-b">LIVE</div>
        <div className="data-satellite satellite-c">ML</div>
      </div>

      <div className="floating-glass-card glass-card-a">
        <span className="glass-dot" />
        <span className="glass-line wide" />
        <span className="glass-line" />
      </div>
      <div className="floating-glass-card glass-card-b">
        <span className="glass-dot" />
        <span className="glass-line wide" />
        <span className="glass-line" />
      </div>
    </div>
  );
}
