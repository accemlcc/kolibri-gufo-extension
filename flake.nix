{
  description = "Pinned Gufo source-extension package for Aleph-Alpha Kolibri 1.1 / Bienenelfe 1.1";
  inputs.gufo.url = "github:gufo-org/gufo/f816a9bfb13f959ef7a533f5d0dcf1b67ca36f21";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
    lib.x86_64-linux.mkServe = args: gufo.lib.mkGufoServe (args // {
      system = "x86_64-linux";
      gufo = self.packages.x86_64-linux.default;
    });
  };
}
