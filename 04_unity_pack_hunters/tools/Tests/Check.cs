namespace PackHunters.Tests;

/// <summary>Minimal assertions, so the tests need no downloaded packages.</summary>
public static class Check
{
    /// <summary>Fails the current test unless a condition holds.</summary>
    public static void That(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    /// <summary>Fails the current test unless two numbers are close to each other.</summary>
    public static void Close(float actual, float expected, float tolerance, string message) =>
        That(MathF.Abs(actual - expected) <= tolerance, $"{message}: {actual} instead of {expected}");
}
