import type { Metadata } from "next";
import PremiumBackdrop from "./PremiumBackdrop";
import "./globals.css";
import "./premium.css";

export const metadata: Metadata = {
  title: "Cricket Intelligence",
  description: "Premium live cricket innings-total intelligence across T20, ODI and Test.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <PremiumBackdrop />
        <div className="app-layer">{children}</div>
      </body>
    </html>
  );
}
