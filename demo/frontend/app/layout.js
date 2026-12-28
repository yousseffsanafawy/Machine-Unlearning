import "@fontsource-variable/manrope";
import "@fontsource/ibm-plex-mono/500.css";
import "./style.css";

export const metadata = {
  title: "Forget Me · Identity unlearning",
  description: "Compare identity removal methods using paired ResNet-18 experiments on LFW.",
};

export default function RootLayout({ children }) {
  return <html lang="en"><body>{children}</body></html>;
}
