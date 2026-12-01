                <StatusPill
                  label={
                    p.status === "available"
                      ? `Available${p.version ? ` v${p.version}` : ""}`
                      : p.status === "unreachable"
                        ? "Unreachable"
                        : "Not installed"
                  }
                  tone={p.status === "available" ? "ok" : "bad"}
                />