Shader "Pack Hunters/Soft"
{
    Properties
    {
        _Color ("Color", Color) = (1, 1, 1, 1)
        _Rim ("Light at the edges", Range(0, 1)) = 0.35
        _Glow ("Own light", Range(0, 1)) = 0
        _Grid ("Strength of the floor grid", Range(0, 1)) = 0
    }

    SubShader
    {
        Tags { "RenderType" = "Opaque" }

        CGPROGRAM
        #pragma surface Shade Lambert fullforwardshadows addshadow
        #pragma target 3.0

        fixed4 _Color;
        half _Rim;
        half _Glow;
        half _Grid;

        struct Input
        {
            float3 viewDir;
            float3 worldPos;
        };

        half GridLine(float2 position)
        {
            float2 cell = position / 2;
            float2 distanceInPixels = abs(frac(cell - 0.5) - 0.5) / max(fwidth(cell), 0.0001);
            return 1 - saturate(min(distanceInPixels.x, distanceInPixels.y));
        }

        void Shade(Input input, inout SurfaceOutput output)
        {
            half edge = 1 - saturate(dot(normalize(input.viewDir), output.Normal));
            output.Albedo = _Color.rgb;
            output.Emission = _Color.rgb * (_Glow + _Rim * edge * edge * edge);
            output.Emission += _Grid * GridLine(input.worldPos.xz);
        }
        ENDCG
    }
}
