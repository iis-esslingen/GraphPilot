import networkx as nx


def get_road_label(graph, node):
    ret = ""
    ret += (
        ""
        if "waypoint_road_id" not in graph.nodes[node]
        else f"{graph.nodes[node]['waypoint_road_id']}"
    )
    ret += (
        ""
        if "waypoint_lane_id" not in graph.nodes[node]
        else f", {graph.nodes[node]['waypoint_lane_id']}"
    )
    return ret


def draw_carla_map_graph(
    graph, title=None, colors=None, show=False, anim=False, edgecolors="k", road_labels=False
):
    import matplotlib.pyplot as plt

    graph = nx.induced_subgraph(
        graph,
        [node for node in graph.nodes if "landmark" not in graph.nodes[node]["sem_class"]],
    )
    if "node_size" in graph.graph:
        node_size = [graph.graph["node_size"][node] for node in graph.nodes]
    else:
        node_size = 20
    if not anim:
        plt.figure()
    pos = {
        node: (xyz[0], xyz[1])
        for node, xyz in nx.get_node_attributes(graph, "vertex").items()
        if node in graph.nodes
    }
    if colors is not None or "node_colors" in graph.graph:
        if colors is None and graph.graph["node_colors"] is not None:
            colors = [
                "yellow"
                if "junction_boundary" in graph.nodes[node]["sem_class"]
                else graph.graph["node_colors"][node]
                for node in graph.nodes
            ]
        nx.draw(graph, pos, node_color=colors, node_size=node_size, edgecolors=edgecolors)
    else:
        nx.draw(graph, pos, node_size=node_size, edgecolors=edgecolors)

    if road_labels:
        nx.draw_networkx_labels(
            graph,
            pos,
            {
                node: get_road_label(graph, node)
                for node, _ in nx.get_node_attributes(graph, "vertex").items()
            },
        )
    if title is not None:
        plt.savefig(f"{title}.png", format="PNG", dpi=1000)
    if show:
        plt.show(block=not anim)
    if not anim:
        plt.close()


def sanitize_graph(graph: nx.Graph) -> nx.Graph:
    for _n, data in graph.nodes(data=True):
        for attr in list(data.keys()):
            if isinstance(attr, str) and ":" in attr:
                val = data.pop(attr)
                data[attr.replace(":", "_")] = val
        for attr, val in list(data.items()):
            if isinstance(val, str) and ":" in val:
                data[attr] = val.replace(":", "_")

    if graph.is_multigraph():
        edges = graph.edges(keys=True, data=True)
    else:
        edges = ((u, v, None, d) for u, v, d in graph.edges(data=True))
    for _u, _v, _k, data in edges:
        for attr in list(data.keys()):
            if isinstance(attr, str) and ":" in attr:
                val = data.pop(attr)
                data[attr.replace(":", "_")] = val
        for attr, val in list(data.items()):
            if isinstance(val, str) and ":" in val:
                data[attr] = val.replace(":", "_")

    mapping = {
        old_key: old_key.replace(":", "_")
        for old_key in graph.nodes()
        if isinstance(old_key, str) and ":" in old_key
    }
    if mapping:
        graph = nx.relabel_nodes(graph, mapping)

    for node in graph.nodes():
        if hasattr(node, "name") and isinstance(node.name, str):
            node.name = node.name.replace(":", "_")

    return graph


def export_to_image(graph, filename):
    from networkx.drawing import nx_pydot

    fn = filename.lower()
    if not (fn.endswith(".jpg") or fn.endswith(".jpeg") or fn.endswith(".png")):
        raise ValueError("Method only supports saving as .jpg, .jpeg, or .png")
    graph = sanitize_graph(graph)
    pydot_graph = nx_pydot.to_pydot(graph)
    if fn.endswith((".jpg", ".jpeg")):
        pydot_graph.write_jpg(filename)
    else:
        pydot_graph.write_png(filename)


def draw_graph(graph, filename, layout="spring", figsize=(10, 10)):
    """Draw a NetworkX graph with Matplotlib and save to `filename`."""
    import matplotlib.pyplot as plt

    if layout == "spring":
        pos = nx.spring_layout(graph)
    elif layout == "shell":
        pos = nx.shell_layout(graph)
    elif layout == "spectral":
        pos = nx.spectral_layout(graph)
    elif layout == "random":
        pos = nx.random_layout(graph)
    elif layout == "graphviz":
        pos = nx.nx_agraph.graphviz_layout(graph, prog="dot")
    else:
        raise ValueError(f"Unknown layout {layout!r}")

    plt.figure(figsize=figsize)
    ax = plt.gca()
    ax.set_title("Scene Graph", fontsize=14)
    ax.axis("off")

    nx.draw_networkx_nodes(graph, pos, node_size=300, alpha=0.9)
    if graph.is_directed():
        nx.draw_networkx_edges(
            graph, pos, arrowstyle="->", arrowsize=10, connectionstyle="arc3,rad=0.1"
        )
    else:
        nx.draw_networkx_edges(graph, pos)

    labels = {n: getattr(n, "name", str(n)) for n, _ in graph.nodes(data=True)}
    nx.draw_networkx_labels(graph, pos, labels, font_size=8)

    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()
