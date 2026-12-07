class PrintObserver:

    def before_add_edge(self, graph, u, v, label):
        print(
            "before add:",
            u,
            v,
            label,
        )

    def after_add_edge(
        self,
        graph,
        u,
        v,
        label,
        new_vertex,
    ):
        print(
            "after add:",
            u,
            v,
            label,
            "new_vertex:",
            new_vertex,
        )

    def before_glue(self, graph, vertices):
        print("before glue:", vertices)

    def after_glue(self, graph, vertices):
        print("after glue:", vertices)