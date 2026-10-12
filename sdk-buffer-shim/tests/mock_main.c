#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv)
{
    if (argc != 5) return 91;
    int flags = RTLD_LAZY | RTLD_LOCAL;
    if (!strcmp(argv[4], "deepbind")) flags |= RTLD_DEEPBIND;
    void *tool = dlopen(argv[1], flags);
    if (!tool) { fprintf(stderr, "%s\n", dlerror()); return 92; }
    int (*run)(int, int) = NULL;
    void *sym = dlsym(tool, "run_case");
    if (!sym) return 93;
    memcpy(&run, &sym, sizeof(run));
    int result = run(atoi(argv[2]), atoi(argv[3]));
    puts(result ? "CPU_ABI_PASS" : "CPU_ABI_FAIL");
    return result ? 0 : 94;
}
