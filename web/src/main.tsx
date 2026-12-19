import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { api, type Images, type Us } from "./api";
import { BoardPage } from "./BoardPage";
import { Home } from "./Home";
import { ImagesContext } from "./parts";
import "./style.css";

function App() {
  const [url, setUrl] = useState(() => new URL(location.href));
  const [images, setImages] = useState<Images>({ champions: {}, teams: {} });

  useEffect(() => {
    api.images().then(setImages, () => {}); // without images the app shows initials
    const onBack = () => setUrl(new URL(location.href));
    addEventListener("popstate", onBack);
    return () => removeEventListener("popstate", onBack);
  }, []);

  const go = (path: string) => {
    history.pushState(null, "", path);
    setUrl(new URL(location.href));
    scrollTo(0, 0);
  };

  const id = url.pathname.match(/^\/board\/([^/]+)$/)?.[1];
  const us: Us = url.searchParams.get("us") === "b" ? "b" : "a";
  return (
    <ImagesContext value={images}>
      {id ? <BoardPage key={`${id}${us}`} id={id} us={us} go={go} /> : <Home go={go} />}
      <footer>
        Fearless Planner isn't endorsed by Riot Games and doesn't reflect the views or opinions of
        Riot Games or anyone officially involved in producing or managing Riot Games properties.
        Riot Games, and all associated properties are trademarks or registered trademarks of Riot
        Games, Inc.
      </footer>
    </ImagesContext>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
