  const [active, setActive] = useState("faiss");
  const current = providers.find((p) => p.provider === active);
  const caps = current?.capabilities ?? null;
  const ready = current?.status === "available";