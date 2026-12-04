/**
 * Fetch a PDF page image (with the login token) and give back a local URL
 * for an <img>. An <img src="/api/..."> cannot send the Authorization header,
 * so the image is downloaded with fetch() and shown from memory (a blob URL).
 * The URL is released when the page changes or the panel closes.
 */
import { useEffect, useState } from "react";
import { describeError, getPageImage } from "@/lib/api";

interface PageImage {
  url: string | null;
  error: string | null;
}

export function usePageImage(token: string, docId: string, page: number | null): PageImage {
  const [image, setImage] = useState<PageImage>({ url: null, error: null });

  useEffect(() => {
    if (page === null) return; // DOCX: no page images
    const controller = new AbortController();
    let url: string | null = null;
    setImage({ url: null, error: null });
    getPageImage(token, docId, page, controller.signal)
      .then((blob) => {
        url = URL.createObjectURL(blob);
        setImage({ url, error: null });
      })
      .catch((e) => {
        if (!controller.signal.aborted) setImage({ url: null, error: describeError(e) });
      });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [token, docId, page]);

  return image;
}
