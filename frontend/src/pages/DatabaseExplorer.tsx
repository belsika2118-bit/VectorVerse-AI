                <StatusPill
                  label={
                    p.status === "available"
                      ? `Available${p.version ? ` v${p.version}` : ""}`
                      : p.status === "unreachable"
                        ? "Unreachable"
                        : p.status === "not_configured"
                          ? "Not configured"
                          : "Not installed"
                  }
                  tone={p.status === "available" ? "ok" : p.status === "not_configured" ? "pending" : "bad"}
                />